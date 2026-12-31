# File: scenarios/bl_tailor_fasten.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A trimming fastened to a piece of cloth, judged by the mesh Blender evaluates
# for it. No solve is needed.
#
#   A. sits_and_turns: on a frame where the cloth is curled the trimming is on
#      it, faces the way it faces and keeps its shape.
#   B. over_a_fold: a small fold under it does not swallow it.
#   C. same_place_on_a_new_mesh: the piece gets a finer mesh.
#   D. sides: outside whichever way the faces look, on a mirrored pattern
#      unmirrored, and inside when asked; lift and turn.
#   E. never_cloth: no group and no pattern takes it, and an object of a group
#      is refused.
#      Merge pairs and the snap refuse it by name, and the pulldowns leave it out.
#   F. bends: every point on the cloth, and none beyond its edge.
#   G. on_the_view: it lies on the thickness of the finished view; one that
#      bends reads the view, but not while the view rests.
#   H. every_surface: the tools, the Python API and the buttons do the same;
#      settings left out stay; a refusal changes nothing.
#   I. a_click: what a ray from the pointer finds, through the view.
#   J. undone_released_and_opened: an undo step, no leftovers, and it is still
#      there in the saved file.
#   K. stitches_on_the_pattern: drawn at the u and v of the piece, they lie on
#      it and look out, on a mirrored pattern too.
#   M. flat_without_a_uv_map: a piece made flat is its own pattern, in any plane
#      and size, without a UV map written on it; a bent one is refused.
#   N. rests_on_its_back: also with its origin in its middle or above it.
#   O. topstitch: whole stitches, inside a cut edge whichever way the run goes, and
#      round corners; made again by name; from the tool, Python and the button.
#      along_a_path: across the mesh, and a bar tack; what would hang over the
#      edge is left out and counted; from vertices clicked in order.  On a coarse
#      piece a small bar finds the triangle it lies on.
#   P. a_press_beside_the_view_reaches_the_button: while Fasten runs, a press on
#      the sidebar or another editor ends it and goes on to what is there.
#   S. goes_on_over_a_seam: one that bends lies on the piece sewn there, however
#      that one is drawn; past any other edge it is left out and counted.
#   T. over_the_edge_of_a_patch: it lies straight on, on the cloth below, however
#      that is drawn.
#   U. in_a_sharp_fold_on_its_own_side: a row across cloth in sharp folds stays on
#      the front of the finished view, and one on the inside on its back.
#   Y. a buttonhole lies on the view with its dark slit, is made again by its name, and is
#      refused where it does not fit.
#   X. stitch dents: the view finds in the image the furrow of each row, and only there; it
#      is painted when a row changed, and goes with the view.
#   V. handmade: at 0 exactly as without it; at 1 a row and a round button differ, within
#      limits, and nothing leaves the cloth; a bar tack and a square plate stay.
#   W. on_a_pocket_that_gapes: a tack in its corner lies on the pocket, not on the
#      cloth that goes on under it.
#   Q. on_a_flap_folded_back: on its top, not between it and the cloth it lies on.
#   R. thread_on_a_stitch_line: its stitches lie on the edges of the line, flat and
#      curled, follow it when it is drawn again, and a click takes them off.
#   L. the_view_is_no_cloth: merge pairs and the snap refuse the finished view.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import math
import os
import tempfile
import traceback
import numpy as np
from mathutils import Vector

result.setdefault("errors", [])


def _curled_sheet(name, n, curl=True, flip=False, mirror=False, at=0.0):
    # A square of 1 m, flat on frame 1 and half a cylinder about y on frame 10.
    t = np.linspace(0.0, 1.0, n + 1)
    x, y = (a.ravel() for a in np.meshgrid(t, t))
    rows = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)
            for j in range(n) for i in range(n)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(a + at, b, 0.0) for a, b in zip(x, y)], [], [f[::-1] for f in rows] if flip else rows)
    layer = mesh.uv_layers.new(name="Pattern")
    for loop in mesh.loops:
        k = loop.vertex_index
        layer.uv[loop.index].vector = (-x[k] if mirror else x[k], y[k])
    return mesh, np.stack([at + 0.5 - np.cos(np.pi * x) / np.pi, y, np.sin(np.pi * x) / np.pi], axis=1)


def _object(name, *args, **kwargs):
    mesh, curled = _curled_sheet(name, *args, **kwargs)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    _curl(obj, curled)
    bpy.context.scene.frame_set(bpy.context.scene.frame_current)     # the keys apply
    return obj


def _curl(obj, curled):
    obj.shape_key_add(name="Basis")
    key = obj.shape_key_add(name="Curl")
    key.data.foreach_set("co", curled.ravel())
    key.value = 0.0
    key.keyframe_insert("value", frame=1)
    key.value = 1.0
    key.keyframe_insert("value", frame=10)


try:
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    mod = lambda n: __import__(pkg + "." + n, fromlist=["x"])
    groups, registry = mod("models.groups"), mod("core.uuid_registry")
    ops, view_ops = mod("mesh_ops.fasten_ops"), mod("mesh_ops.finished_ops")
    solver = mod("ops.api").solver
    scene = bpy.context.scene

    def refuses(fn):
        try:
            fn()
        except (ValueError, RuntimeError) as exc:       # RuntimeError: a button's error report
            return str(exc)
        return ""

    def button(name, radius=0.03):
        # 16 points at its base, 16 above them; x is marked by the first.
        t = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        verts = [(radius * np.cos(a), radius * np.sin(a), z) for z in (0.0, 0.01) for a in t]
        faces = [(i, (i + 1) % 16, (i + 1) % 16 + 16, i + 16) for i in range(16)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        obj.location = (3.0, 2.0, 1.0)
        return obj

    def points(obj):
        got = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = got.to_mesh()
        pts = np.array([(obj.matrix_world @ v.co)[:] for v in mesh.vertices]).reshape(-1, 3)
        got.to_mesh_clear()
        return pts

    def pose(obj):
        # The middle of its base, the way it faces, the way its x points.
        p = points(obj)
        low, high = p[:16].mean(axis=0), p[16:].mean(axis=0)
        return low, (high - low) / np.linalg.norm(high - low), (p[0] - low) / np.linalg.norm(p[0] - low)

    def curled(x, y):
        return (np.array([0.5 - math.cos(math.pi * x) / math.pi, y, math.sin(math.pi * x) / math.pi]),
                np.array([-math.cos(math.pi * x), 0.0, math.sin(math.pi * x)]))

    near = lambda a, b, tol: float(np.linalg.norm(np.asarray(a) - np.asarray(b))) < tol

    cloth = _object("Cloth", 20)
    b1 = button("B1")
    made = points(b1)
    size = lambda p: np.linalg.norm(p[:, None] - p[None], axis=2)
    solver.fasten("B1", "Cloth", at=(0.3, 0.62))
    scene.frame_set(1)
    flat = pose(b1)
    flat_ok = near(flat[0], (0.3, 0.62, 0.0), 1e-5) and near(flat[1], (0, 0, 1), 1e-4) and near(flat[2], (1, 0, 0), 1e-4)
    scene.frame_set(10)
    at, way = curled(0.3, 0.62)
    now = pose(b1)
    a = {"off": [float(v) for v in now[0] - at], "faces": float(now[1] @ way), "flat_ok": flat_ok,
         "shape": float(np.abs(size(points(b1)) - size(made)).max())}
    mcp_check(result, "A_sits_and_turns",
              flat_ok and near(now[0], at, 0.002) and a["faces"] > 0.999 and a["shape"] < 1e-5, a)

    # A ridge of 4 mm that runs under one side of the button.
    scene.frame_set(1)
    fold = _object("Fold", 100)
    ridge = [k for k, v in enumerate(fold.data.vertices) if abs(v.co.x - 0.52) < 1e-4]
    for k in ridge:
        fold.data.shape_keys.key_blocks["Basis"].data[k].co.z = 0.004
    b2 = button("B2")
    solver.fasten("B2", "Fold", at=(0.5, 0.5))
    p = points(b2)[:16]
    # What of the ridge is above the plane of the base, inside the button.
    low, up, _x = pose(b2)
    over = max(float((np.array([0.52, y, 0.004]) - low) @ up) for y in np.linspace(0.48, 0.52, 9))
    mcp_check(result, "B_over_a_fold", over < 0.0015 and up[2] > 0.95, {"over": over, "up": [float(v) for v in up]})

    old = cloth.data
    mesh, curl = _curled_sheet("Finer", 33)
    cloth.shape_key_clear()
    cloth.data = mesh
    _curl(cloth, curl)
    bpy.data.meshes.remove(old)
    scene.frame_set(10)
    again = pose(b1)
    mcp_check(result, "C_same_place_on_a_new_mesh", near(again[0], at, 0.002) and again[1] @ way > 0.999,
              {"off": [float(v) for v in again[0] - at]})

    scene.frame_set(1)
    sides = {}
    for name, flip, mirror in (("Plain", False, False), ("Flipped", True, False), ("Mirrored", False, True), ("Both", True, True)):
        piece = _object(name, 8, flip=flip, mirror=mirror, at=4.0)
        one = button("On" + name)
        u = -0.4 if mirror else 0.4
        for inside in (False, True):
            solver.fasten(one.name, name, at=(u, 0.3), inside=inside)
            low, up, x = pose(one)
            p = points(one)
            # Its second point is at a small angle from x towards y: a mirrored button has it on the other side.
            hand = float(np.cross(p[0] - low, p[1] - low) @ up)
            faces = -1.0 if flip else 1.0
            sides[name + str(inside)] = [near(low, (4.4, 0.3, 0.0), 1e-4), round(float(up[2]) * faces), hand > 0.0,
                                         round(float(x[0]) * (-1.0 if mirror else 1.0), 3)]
    solver.fasten("OnPlain", "Plain", at=(0.4, 0.3), inside=False, lift=0.02, turn=90)
    low, up, x = pose(bpy.data.objects["OnPlain"])
    kept = solver.fasten("OnPlain", "Plain", at=(0.5, 0.3))
    sides["lift"] = [near(low, (4.4, 0.3, 0.02), 1e-4), near(x, (0, 1, 0), 1e-3), kept["lift"], kept["turn"]]
    want = {name + str(inside): [True, -1 if inside else 1, True, 1.0]
            for name in ("Plain", "Flipped", "Mirrored", "Both") for inside in (False, True)}
    want["lift"] = [True, True, 0.02, 90.0]
    mcp_check(result, "D_sides", sides == want, sides)

    bpy.ops.object.create_group()
    group = next(groups.iterate_active_object_groups(scene))
    group.object_type = "SHELL"
    item = group.assigned_objects.add()
    item.name, item.uuid = cloth.name, registry.get_or_create_object_uuid(cloth)
    tools = mod("mcp.decorators").get_handler_registry()
    call = lambda name, /, **kw: tools[name]["func"](kw)
    said = mod("mcp.handlers.group").add_objects_to_group({"group_uuid": group.uuid, "object_names": ["B1"]})
    e = {"group": said.get("status"), "why": "fastened" in str(said),
         "count": len(group.assigned_objects),
         "pattern": [n for n in mod("nodes.world").World(scene).scene_objects() if n in ("B1", "Cloth")],
         "cloth": refuses(lambda: solver.fasten("Cloth", "Plain", at=0))}
    tie = lambda name: call("add_merge_pair", object_a=name, object_b="Cloth")
    snap = lambda name: call("snap_to_vertices", object_a="Cloth", object_b=name)
    e["pair"] = [[fn("B1")["status"], "fastened" in str(fn("B1"))] for fn in (tie, snap)]
    # Listed until it is fastened, also with an identity.
    registry.get_or_create_object_uuid(b1)
    listed = lambda: "B1" in [i[1] for i in mod("ui.state").get_snap_objects(None, bpy.context)]
    kept = ops.described(b1)
    e["listed"] = [listed()]
    ops.release(b1)
    e["listed"].append(listed())
    solver.fasten("B1", "Cloth", at=kept["at"])
    bpy.context.view_layer.objects.active = b1
    e["pick"] = [sorted(bpy.ops.object.pick_snap_object(target="A")), len(groups.get_addon_data(scene).state.merge_pairs)]
    mcp_check(result, "E_never_cloth", e["group"] == "error" and e["why"] and e["count"] == 1
              and e["pattern"] == ["Cloth"] and e["pair"] == [["error", True]] * 2
              and e["listed"] == [False, True] and e["pick"] == [["CANCELLED"], 0] and "simulated" in e["cloth"], e)

    # A strip of 0.2 m that hangs 0.05 over the edge of the cloth.
    strip, _curled = _curled_sheet("Strip", 10)
    strip.transform(__import__("mathutils").Matrix.Diagonal((0.2, 0.02, 1.0, 1.0)))
    strip = bpy.data.objects.new("Strip", strip)
    scene.collection.objects.link(strip)
    solver.fasten("Strip", "Cloth", at=(0.85, 0.5), lift=0.001, bend=True)
    scene.frame_set(10)
    p = points(strip)
    middle = np.array([0.5, 0.0, 0.0])
    r_ = np.linalg.norm((p - middle)[:, [0, 2]], axis=1)
    f = {"points": len(p), "of": len(strip.data.vertices), "off": [float(r_.min() - 1 / math.pi), float(r_.max() - 1 / math.pi)],
         "low": float(p[:, 2].min())}
    mcp_check(result, "F_bends", 60 <= f["points"] < f["of"] and 0.0002 < f["off"][0] and f["off"][1] < 0.0012, f)

    # Stitches drawn on the pattern, along a line that curves, on both hands.
    stitches = {}
    for name, sign in (("Cloth", 1.0), ("Mirrored", -1.0)):
        t = np.linspace(0.1, 0.9, 40)
        line = np.stack([sign * t, 0.5 + 0.2 * np.sin(np.pi * t)], axis=1)
        verts = [(float(u), float(v) + w, 0.0) for u, v in line for w in (-0.001, 0.001)]
        # The faces look out of the drawing, towards z.
        mesh = bpy.data.meshes.new("Stitches")
        mesh.from_pydata(verts, [], [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1)[::int(sign)] for i in range(39)])
        row = bpy.data.objects.new("Stitches" + name, mesh)
        scene.collection.objects.link(row)
        solver.fasten(row.name, name, bend=True, lift=0.0005)
        p = points(row)
        p[:, 0] -= 0.0 if sign > 0 else 4.0
        want = np.array([curled(u, v)[0] for u, v in zip(t, line[:, 1])])
        out = np.array([curled(u, 0.0)[1] for u in t])
        got = row.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        looks = min(float(np.array(f.normal) @ out[i]) for i, f in enumerate(got.polygons))
        stitches[name] = [float(np.linalg.norm((p[::2] + p[1::2]) / 2 - want, axis=1).max()), looks]
    # Without ``at`` a fastened one keeps its place, rigid or bending.
    stitches["kept"] = []
    button("BK")
    for bend in (False, True):
        first = solver.fasten("BK", "Cloth", at=(0.3, 0.4), bend=bend)
        again = solver.fasten("BK", "Cloth", lift=0.01)
        stitches["kept"].append(again["at"] == first["at"] and again["bend"] == bend)
    solver.unfasten("BK")
    stitches["none"] = refuses(lambda: solver.fasten("BK", "Cloth"))
    bpy.data.objects.remove(bpy.data.objects["BK"])
    solver.fasten("StitchesCloth", "Cloth", at=(0.5, 0.5))
    stitches["placed"] = ops.described(bpy.data.objects["StitchesCloth"])["at"]
    mcp_check(result, "K_stitches_on_the_pattern",
              stitches["Cloth"][0] < 0.002 and stitches["Mirrored"][0] < 0.01 and stitches["Cloth"][1] > 0.95
              and stitches["Mirrored"][1] > 0.9 and "Say where" in stitches["none"] and stitches["placed"] == [0.5, 0.5]
              and all(stitches["kept"]), stitches)

    # Two pieces sewn at x = 7, with a view.
    scene.frame_set(1)
    left, right = _object("L", 10, at=6.0), _object("R", 10, at=7.0)
    for obj in (left, right):
        obj.shape_key_clear()
        item = group.assigned_objects.add()
        item.name, item.uuid = obj.name, registry.get_or_create_object_uuid(obj)
    bpy.context.view_layer.update()
    mod("mesh_ops.seam_ops").add_seam(scene, left, [j * 11 + 10 for j in range(11)], right, [j * 11 for j in range(11)], name="s")
    b3 = button("B3")
    solver.fasten("B3", "L", at=(0.5, 0.5))
    flat_strip = strip.copy()
    flat_strip.name = "Tape"
    scene.collection.objects.link(flat_strip)
    solver.fasten("Tape", "L", at=(0.2, 0.2), lift=0.0, bend=True)
    heights = lambda: [round(float(pose(b3)[0][2]), 5), round(float(points(flat_strip)[:, 2].mean()), 5)]
    g = {"before": heights()}
    solver.add_finished_view(["L"], thickness=0.01)
    reads = lambda: [ops.setting(o, "View") is not None for o in (b3, flat_strip)]
    g["view"], g["reads"] = heights(), reads()
    hold = mod("core.finished_hold")
    hold.hold(scene)
    g["resting"] = reads()
    hold.release()
    g["back"] = reads()
    mod("mesh_ops.finished_ops").finished_view(scene, bpy.data.objects["L"]).ppf_finished.thickness = 0.02
    g["thicker"] = heights()
    solver.remove_finished_view()
    g["after"], g["reads_after"] = heights(), reads()
    mcp_check(result, "G_on_the_view", g == {
        "before": [0.0, 0.0], "view": [0.005, 0.005], "reads": [False, True], "resting": [False, False],
        "back": [False, True], "thicker": [0.01, 0.01], "after": [0.0, 0.0], "reads_after": [False, False]}, g)

    solver.add_finished_view(["L"])
    called = view_ops.finished_view(scene).name
    v = [[tie(called)["status"], "finished view" in str(tie(called))], [snap(called)["status"], "finished view" in str(snap(called))]]
    mcp_check(result, "L_the_view_is_no_cloth", v == [["error", True]] * 2, v)
    ray = lambda z: ops.cloth_under(bpy.context, b3, Vector((6.5, 0.52, z)), Vector((0.0, 0.0, -1.0 if z > 0 else 1.0)))
    top, under = ray(1.0), ray(-1.0)
    nothing = ops.cloth_under(bpy.context, b3, Vector((50.0, 50.0, 1.0)), Vector((0.0, 0.0, -1.0)))
    i_ = [top[0].name, [round(v, 4) for v in top[1]], top[2], under[0].name, under[2], nothing]
    mcp_check(result, "I_a_click", i_ == ["L", [0.5, 0.52], False, "L", True, None], i_)
    solver.remove_finished_view()

    h = {}
    b4 = button("B4")
    h["tool"] = call("fasten", object_name="B4", piece="L", vertex=60)
    h["listed"] = [[o["object"], o["piece"]] for o in call("list_fastened")["fastened"] if o["object"] in ("B4", "Tape")]
    h["same"] = [o for o in solver.get_fastened() if o["object"] == "B4"][0]["at"]
    before = ops.described(b4)
    h["refused"] = [call("fasten", object_name="B4", piece="Nope")["status"],
                    call("fasten", object_name="B4", piece="L", vertex=1, at=[0.0, 0.0])["status"],
                    refuses(lambda: solver.fasten("B4", "L", at=(5.0, 5.0))),
                    refuses(lambda: solver.fasten("B4", "L", at=100000)),
                    refuses(lambda: solver.fasten("B4", "B4", at=0)),
                    refuses(lambda: solver.fasten("B4", "B3", at=0)),
                    refuses(lambda: solver.fasten("Nope", "L", at=0))]
    thread = button("Thread")
    thread.parent = b4
    h["refused"].append(refuses(lambda: solver.fasten("B4", "L", at=0)))
    bpy.data.objects.remove(thread)
    h["unchanged"] = ops.described(b4) == before
    bpy.context.view_layer.objects.active = b4
    bpy.ops.object.tailor_fasten_bend()
    h["bend"] = ops.setting(b4, "Bend")
    bpy.ops.object.tailor_unfasten()
    h["button"] = [ops.modifier(b4) is None, bpy.ops.object.tailor_unfasten.poll(), near(pose(b4)[0], (3, 2, 1), 1e-5)]
    h["twice"] = call("unfasten", object_name="B4")["status"]
    curve = bpy.data.curves.new("Cord", "CURVE")
    curve.dimensions, curve.bevel_depth = "3D", 0.004
    line = curve.splines.new("POLY")
    line.points.add(1)
    line.points[0].co, line.points[1].co = (-0.05, 0.0, 0.004, 1.0), (0.05, 0.0, 0.004, 1.0)
    cord = bpy.data.objects.new("Cord", curve)
    scene.collection.objects.link(cord)
    solver.fasten("Cord", "L", at=(0.5, 0.5))
    p = points(cord)
    h["curve"] = [round(float(v), 3) for v in (*p.min(axis=0), *p.max(axis=0))]
    mcp_check(result, "H_every_surface",
              h["tool"].get("status") == "success" and h["listed"] == [["Tape", "L"], ["B4", "L"]]
              and h["same"] == [0.5, 0.5] and h["refused"][:2] == ["error", "error"] and all(h["refused"][2:])
              and h["unchanged"] and h["bend"] and h["button"] == [True, False, True] and h["twice"] == "error"
              and h["curve"] == [6.45, 0.496, 0.0, 6.55, 0.504, 0.008], h)

    # ----- M, N -----------------------------------------------------
    from mathutils import Matrix
    bare = _object("Bare", 10)
    bare.data.uv_layers.remove(bare.data.uv_layers[0])
    bare.matrix_world = Matrix.LocRotScale((0.0, 9.0, 0.0), Matrix.Rotation(math.pi / 2, 3, "X"), (2.0, 2.0, 2.0))
    b5 = button("B5")
    m = {"at": solver.fasten("B5", "Bare", at=(0.6, 1.4))["at"]}
    scene.frame_set(1)
    m["flat"] = [round(float(x), 3) for x in pose(b5)[0]]
    scene.frame_set(10)
    place, _way = curled(0.3, 0.7)
    m["curled"] = near(pose(b5)[0], bare.matrix_world @ Vector(place), 0.02)
    scene.frame_set(1)
    met = ops.cloth_met(bpy.context, lambda o: o is bare, Vector((0.6, 5.0, 1.4)), Vector((0.0, 1.0, 0.0)))
    m["click"] = [round(x, 3) for x in met[1]]
    m["vertex"] = solver.fasten("B5", "Bare", at=36)["at"]
    m["kept"] = [len(bare.data.uv_layers), ops.FLAT in bare.data.attributes]
    bent = _object("Bent", 10)
    bent.data.uv_layers.remove(bent.data.uv_layers[0])
    bent.shape_key_clear()
    bent.data.vertices[60].co.z += 0.1
    m["bent"] = [refuses(lambda: solver.fasten("B5", "Bent", at=0)), ops.FLAT in bent.data.attributes]
    mcp_check(result, "M_flat_without_a_uv_map",
              m["at"] == [0.6, 1.4] and m["flat"] == [0.6, 9.0, 1.4] and m["curled"] and m["click"] == [0.6, 1.4]
              and m["vertex"] == [0.6, 0.6] and m["kept"] == [0, True] and "Unwrap" in m["bent"][0] and not m["bent"][1], m)

    n = {}
    for low in (0.0, -0.005, 0.02):
        for v in b5.data.vertices:
            v.co.z = low + (0.01 if v.index > 15 else 0.0)
        solver.fasten("B5", "Bare", at=(0.6, 1.4), lift=0.001)
        base, way, _x = pose(b5)
        n[str(low)] = [round(float((base - (0.6, 9.0, 1.4)) @ way), 4), round(float(way[1]), 3)]
    thick = b5.modifiers.new("Solid", "SOLIDIFY")
    thick.thickness, thick.offset = 0.01, 0.0
    b5.modifiers.move(1, 0)
    solver.fasten("B5", "Bare", at=(0.6, 1.4))
    way = np.array(n["0.0"][1])
    n["modifier"] = round(float(((points(b5) - (0.6, 9.0, 1.4)) @ (0.0, float(way), 0.0)).min()), 4)
    mcp_check(result, "N_rests_on_its_back", all(n[k] == [0.001, -1.0] for k in ("0.0", "-0.005", "0.02")) and n["modifier"] == 0.001, n)

    # ----- Q --------------------------------------------------------
    # A flap caught in a seam and folded back over the cloth: both look up. It is
    # sewn along x = 0. The cloth arches as over a body, so that it has an outside.
    scene.frame_set(1)
    def laid_piece(name, x0, x1, z, flip=False):
        cells = round((x1 - x0) / 0.1)
        verts = [(x0 + 0.1 * i, 20.0 + 0.1 * j, z - (x0 + 0.1 * i - 0.4) ** 2) for j in range(5) for i in range(cells + 1)]
        w = cells + 1
        rows = [(j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i) for j in range(4) for i in range(cells)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], [f[::-1] for f in rows] if flip else rows)
        for loop, uv in zip(mesh.loops, mesh.uv_layers.new(name="Pattern").uv):
            uv.vector = verts[loop.vertex_index][:2]
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        return obj
    flaps = solver.create_group("Flaps", "SHELL")
    q_ = {}
    for name, flip, welded, fold in (("Up", False, True, 178), ("Down", True, True, -178), ("Open", True, True, 0)):
        laid_piece(f"Under {name}", 0.0, 0.8, 0.0)
        laid_piece(f"Flap {name}", 0.0, 0.4, 0.004, flip)
        for part in ("Under ", "Flap "):
            flaps.add(part + name)
        run = lambda w: [j * w for j in range(5)]
        solver.sew_seam(f"Under {name}", run(9), f"Flap {name}", run(5), weld=welded, fold_angle=fold, fold_side=f"Under {name}")
        b9 = button(f"On {name}")
        solver.fasten(b9.name, f"Flap {name}", at=12)
        base, way, _x = pose(b9)
        q_[name] = [bool(way[2] > 0.5)]
        solver.fasten(b9.name, f"Under {name}", at=22)
        q_[name].append(bool(pose(b9)[1][2] > 0.5))
        # A tape over that edge ends there, or goes on where the seam lies open.
        tape = laid_piece(f"Tape {name}", -0.2, 0.2, 0.0)
        tape.scale, tape.data.name = (0.5, 0.1, 0.5), "Tape"
        for v in tape.data.vertices:
            v.co = (v.co.x, v.co.y - 20.2, 0.0)
        over = solver.fasten(tape.name, f"Under {name}", at=(0.05, 20.2), bend=True)
        q_[name].append([over["across"], over["off_cloth"] > 0])
    mcp_check(result, "Q_on_a_flap_folded_back", q_["Up"] == q_["Down"] == [True, True, [[], True]]
              and q_["Open"][2] == [["Flap Open"], False], q_)

    # ----- R --------------------------------------------------------
    lined = _object("Lined", 10)
    lines = mod("mesh_ops.stitch_line_ops")
    solver.create_group("Lined", "SHELL").add("Lined")
    def away(name):
        # How far the middle of each stitch is from the edges of the lines, at most.
        got = lined.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        edges = [[np.array(lined.matrix_world @ got.vertices[v].co) for v in e] for e in lines.edge_ids(lined)[0]]
        worst = 0.0
        for p in points(bpy.data.objects[name]).reshape(-1, mod("core.stitches").POINTS, 3).mean(axis=1):
            worst = max(worst, min(float(np.linalg.norm(p - a - np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1) * (b - a)))
                                   for a, b in edges))
        return round(worst, 4)
    r_ = {"no_line": refuses(lambda: solver.topstitch("Lined", stitch_line="Line 1"))}
    solver.add_stitch_line("Lined", [(0.12, 0.2, 0.0), (0.88, 0.7, 0.0)], name="Line 1")
    r_["made"] = solver.topstitch("Lined", stitch_line="Line 1", length=0.02, gap=0.005, thread=0.001, name="Seen row")
    scene.frame_set(1)
    r_["flat"] = [away("Seen row"), len(points(bpy.data.objects["Seen row"])) // mod("core.stitches").POINTS]
    scene.frame_set(10)
    r_["curled"] = away("Seen row")
    scene.frame_set(1)
    # Drawn again elsewhere: another id. The view takes the thread along, and only then.
    solver.add_stitch_line("Lined", [(0.12, 0.8, 0.0), (0.88, 0.8, 0.0)], name="Line 1")
    r_["left_behind"] = away("Seen row") > 0.05
    solver.add_finished_view(["Lined"])         # the row lies on its thick cloth
    r_["above"] = away("Seen row")
    solver.remove_finished_view()
    r_["followed"] = [away("Seen row"), len(mod("mesh_ops.stitch_ops").threads_of(scene, lined))]
    solver.add_stitch_line("Lined", [(0.12, 0.3, 0.0), (0.88, 0.3, 0.0)], name="Line 2")
    r_["all"] = solver.topstitch("Lined", stitch_line="*", length=0.02, gap=0.005, name="Every line")["stitches"]
    r_["told"] = call("topstitch", piece="Lined", stitch_line="Line 2", length=0.02, gap=0.005, name="One line")["stitches"]
    r_["two"] = refuses(lambda: solver.topstitch("Lined", [0, 1], stitch_line="Line 1"))
    bpy.context.view_layer.objects.active = lined
    r_["off"] = [list(bpy.ops.object.stitch_line_thread(index=0)), "Seen row" in bpy.data.objects, "One line" in bpy.data.objects]
    r_["on"] = [list(bpy.ops.object.stitch_line_thread(index=0, length=0.02, gap=0.005)), "Lined Stitches" in bpy.data.objects]
    # Bent cloth without a UV map has no place for stitches: the button is off.
    lines.add_line(scene, bent, runs=[[0, 1, 2]], name="Line 1")
    bpy.context.view_layer.objects.active = bent
    r_["poll"] = [bpy.ops.object.stitch_line_thread.poll()]
    bpy.context.view_layer.objects.active = lined
    r_["poll"].append(bpy.ops.object.stitch_line_thread.poll())
    mcp_check(result, "R_thread_on_a_stitch_line",
              "no stitch line" in r_["no_line"] and r_["made"]["off_cloth"] == 0 and r_["flat"][0] < 0.001
              and r_["flat"][1] == r_["made"]["stitches"] == 37 and r_["curled"] < 0.004 and r_["left_behind"]
              and r_["followed"][0] < 0.001 and r_["followed"][1] == 1 and 0.0 < r_["above"] < 0.02 and r_["all"] == 2 * r_["told"] and "one of" in r_["two"]
              and r_["off"] == [["FINISHED"], False, True] and r_["on"] == [["FINISHED"], True] and r_["poll"] == [False, True], r_)

    # ----- O --------------------------------------------------------
    scene.frame_set(1)
    o = {}
    _object("Hem", 20)
    edge = list(range(21))                                 # the cut edge at y = 0
    o["api"] = solver.topstitch("Hem", edge, offset=0.01, length=0.02, gap=0.005, thread=0.001, name="Row")
    row = bpy.data.objects["Row"]
    p = points(row)
    o["count"] = [len(p) // mod("core.stitches").POINTS, o["api"]["stitches"]]
    o["row"] = [round(float(x), 4) for x in (p[:, 1].min(), p[:, 1].max(), p[:, 0].min(), p[:, 0].max())]
    o["told"] = call("topstitch", piece="Hem", runs="20-0", offset=0.01, length=0.02, gap=0.005, thread=0.001, name="Row")["object"]
    o["same"] = [bpy.data.objects["Row"] == row, near(points(row).mean(axis=0), p.mean(axis=0), 1e-5), len(points(row)) == len(p)]
    scene.frame_set(10)
    p = points(row)
    off = np.linalg.norm((p - np.array([0.5, 0.0, 0.0]))[:, [0, 2]], axis=1) - 1.0 / math.pi
    o["curled"] = [float(off.min()), float(off.max()), round(float(p[:, 1].mean()), 4)]
    scene.frame_set(1)
    square = [*range(21), *range(41, 441, 21), *range(439, 419, -1), *range(399, -1, -21)]
    o["corners"] = solver.topstitch("Hem", [square], offset=0.1, length=0.02, gap=0.005)["stitches"]
    # Along a path of the pattern, across the mesh: a box with a cross.
    A, B, C, D = (0.31, 0.32), (0.61, 0.32), (0.61, 0.72), (0.31, 0.72)
    box = solver.topstitch("Hem", path=[A, B, C, D, A, C, D, B], length=0.02, gap=0.005, thread=0.001, name="Box")
    p = points(bpy.data.objects["Box"])
    o["box"] = [box["stitches"], box["off_cloth"], [round(float(x), 3) for x in (p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max())]]
    o["box_text"] = call("topstitch", piece="Hem", path="0.31,0.32; 0.61,0.32", length=0.02, gap=0.005, name="Box")["stitches"]
    o["half_off"] = [solver.topstitch("Hem", path=[(0.8, 0.5), (1.2, 0.5)], length=0.02, gap=0.005, name="Box")[k] for k in ("stitches", "off_cloth")]
    bar = solver.bar_tack("Hem", (0.41, 0.52), (0.47, 0.52), width=0.012, thread=0.002, name="Bar")
    p = points(bpy.data.objects["Bar"])
    o["bar"] = [bar["stitches"], [round(float(x), 3) for x in (p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max())]]
    o["bar_told"] = call("bar_tack", piece="Hem", a=[0.41, 0.52], b=[0.47, 0.52], width=0.012, thread=0.002, name="Bar")["object"]
    before = p[:, 2]
    lifted = [solver.bar_tack("Hem", (0.41, 0.52), (0.47, 0.52), width=0.012, thread=0.002, name="Bar", lift=0.02)]
    lifted.append(points(bpy.data.objects["Bar"])[:, 2])
    solver.bar_tack("Hem", (0.41, 0.52), (0.47, 0.52), width=0.012, thread=0.002, name="Bar")       # keeps its lift
    lifted.append(points(bpy.data.objects["Bar"])[:, 2])
    o["lifted"] = [round(abs(float((z - before).mean())), 4) for z in lifted[1:]]
    o["array"] = solver.fasten("B4", "Hem", at=np.array([0.25, 0.5]))["at"]
    solver.unfasten("B4")
    kept = len(bpy.data.objects), len(bpy.data.meshes)
    o["refused"] = [refuses(lambda: solver.topstitch("Hem", "No seam")), refuses(lambda: solver.topstitch("Hem", [3])),
                    refuses(lambda: solver.topstitch("Hem", [0, 99999])), refuses(lambda: solver.topstitch("Hem", edge, name="B4")),
                    refuses(lambda: solver.topstitch("Hem", edge, offset=-0.02)),
                    refuses(lambda: solver.topstitch("Hem")), refuses(lambda: solver.topstitch("Hem", edge, path=[A, B])),
                    refuses(lambda: solver.topstitch("Hem", path=[A, A])), refuses(lambda: solver.topstitch("Hem", path=[(2.0, 2.0), (2.1, 2.0)])),
                    refuses(lambda: solver.bar_tack("Hem", A, A)), refuses(lambda: solver.bar_tack("Hem", A, B, width=0.0005))]
    o["left"] = kept == (len(bpy.data.objects), len(bpy.data.meshes))
    hem = bpy.data.objects["Hem"]
    bpy.context.view_layer.objects.active = hem
    bpy.ops.object.mode_set(mode="EDIT")
    o["none"] = bpy.ops.object.tailor_topstitch.poll()
    ops.seam_ops.select_edges(hem, [(i, i + 1) for i in range(20)])
    o["pressed"] = [list(bpy.ops.object.tailor_topstitch(offset=0.01, length=0.02, gap=0.005)), "Hem Stitches" in bpy.data.objects]
    # Vertices clicked one after another, and the two ends of a bar tack.
    import bmesh
    bpy.context.tool_settings.mesh_select_mode = (True, False, False)
    before = set(bpy.data.objects)
    bm = bmesh.from_edit_mesh(hem.data)
    for v in bm.verts:
        v.select_set(False)
    bm.select_flush(False)
    bm.verts.ensure_lookup_table()
    for k in (90, 98, 266):
        bm.verts[k].select_set(True)
        bm.select_history.add(bm.verts[k])
    bmesh.update_edit_mesh(hem.data)
    o["three"] = refuses(lambda: bpy.ops.object.tailor_bar_tack())
    o["clicked"] = [list(bpy.ops.object.tailor_topstitch(offset=0.0, length=0.02, gap=0.005))]
    bm = bmesh.from_edit_mesh(hem.data)
    bm.select_history.clear()
    o["no_order"] = refuses(lambda: bpy.ops.object.tailor_topstitch())
    bm.verts.ensure_lookup_table()
    bm.verts[266].select_set(False)
    bmesh.update_edit_mesh(hem.data)
    o["clicked"].append(list(bpy.ops.object.tailor_bar_tack(width=0.012, thread=0.002)))
    new = [points(x) for x in bpy.data.objects if x not in before]
    o["clicked"].append(sorted([round(float(x), 3) for x in (*q.min(axis=0)[:2], *q.max(axis=0)[:2])] for q in new))
    bpy.ops.object.mode_set(mode="OBJECT")
    mcp_check(result, "O_topstitch",
              o["count"] == [40, 40] and o["row"] == [0.0095, 0.0105, 0.0, 1.0] and o["told"] == "Row" and o["same"] == [True] * 3
              and o["curled"][0] > -0.002 and o["curled"][1] < 0.002 and abs(o["curled"][2] - 0.01) < 1e-4
              and o["corners"] == 128 and o["array"] == [0.25, 0.5] and all(o["refused"]) and o["left"]
              and o["none"] and o["pressed"] == [["FINISHED"], True], o)
    # On a coarse piece the triangle with the nearest middle may end beside a small bar.
    mesh = bpy.data.meshes.new("Coarse")
    mesh.from_pydata([(5.0, 0.0, 0.0), (6.0, 0.0, 0.0), (5.0, 1.0, 0.0), (4.94, 0.0, 0.0), (4.94, 0.1, 0.0), (4.99, 0.05, 0.0)],
                     [], [(0, 1, 2), (3, 5, 4)])
    layer = mesh.uv_layers.new(name="Pattern")
    for loop in mesh.loops:
        layer.uv[loop.index].vector = mesh.vertices[loop.vertex_index].co[:2]
    coarse = bpy.data.objects.new("Coarse", mesh)
    scene.collection.objects.link(coarse)
    bpy.context.view_layer.update()
    o["coarse"] = refuses(lambda: solver.bar_tack("Coarse", (5.03, 0.05), (5.036, 0.05), width=0.002, name="On coarse"))
    o["beside"] = refuses(lambda: solver.bar_tack("Coarse", (5.9, 0.9), (5.906, 0.9), width=0.002, name="Beside")) != ""
    mcp_check(result, "O_along_a_path",
              o["box"][1] == 0 and near(o["box"][2], (0.31, 0.61, 0.32, 0.72), 2.5e-3) and o["box_text"] == 12
              and o["half_off"] == [8, 8] and o["bar"][0] == 30 and near(o["bar"][1], (0.41, 0.47, 0.514, 0.526), 2.5e-3)
              and o["bar_told"] == "Bar" and o["lifted"] == [0.02, 0.02] and o["three"] and o["coarse"] == "" and o["beside"] and o["no_order"]
              and o["clicked"][:2] == [["FINISHED"], ["FINISHED"]] and len(o["clicked"][2]) == 2, o)

    # A trimming that bends goes on over a seam. Each neighbour is drawn
    # elsewhere on the pattern: turned, mirrored or with its faces the other way.
    import math

    def panel(name, first, turn=0.0, mirror=1.0, reverse=False):
        # 10 cm of a sheet folded along x = 0, from x = first.
        n = 10
        g = np.linspace(0.0, 0.1, n + 1)
        flat = np.array([(first + x, y) for y in g for x in g])
        k = math.radians(25)
        xyz = np.c_[flat[:, 0] * math.cos(k) + 4.0, flat[:, 1], -np.abs(flat[:, 0]) * math.sin(k)]
        faces = [(r * (n + 1) + c, r * (n + 1) + c + 1, (r + 1) * (n + 1) + c + 1, (r + 1) * (n + 1) + c)
                 for r in range(n) for c in range(n)]
        if reverse:
            faces = [f[::-1] for f in faces]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(xyz.tolist(), [], faces)
        uv = flat * (1.0, mirror)
        c, s = math.cos(turn), math.sin(turn)
        uv = uv @ np.array([[c, s], [-s, c]]) + (0.0 if first < 0 else 0.7, 0.0)
        of = [loop.vertex_index for loop in mesh.loops]
        mesh.uv_layers.new(name="Pattern").uv.foreach_set("vector", uv[of].astype("f4").ravel())
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        return obj

    seamed = solver.create_group("Seamed", "SHELL")
    edge_right, edge_left = [r * 11 + 10 for r in range(11)], [r * 11 for r in range(11)]
    us = np.linspace(-0.02, 0.02, 9)
    over = {}
    for case, how in (("plain", {}), ("turned", {"turn": 2.0}), ("mirrored", {"mirror": -1.0}),
                      ("faces", {"reverse": True}), ("unsewn", None)):
        left = panel("L_" + case, -0.1)
        right = panel("R_" + case, 0.0, **(how or {}))
        seamed.add(left.name, right.name)
        if how is not None:
            solver.sew_seam(left.name, ", ".join(map(str, edge_right)), right.name,
                            ", ".join(map(str, edge_left)), name=case)
        mesh = bpy.data.meshes.new("Loop_" + case)
        mesh.from_pydata([(u, v, 0.001) for v in (0.045, 0.055) for u in us], [],
                         [(i, i + 1, i + 10, i + 9) for i in range(8)])
        loop = bpy.data.objects.new("Loop_" + case, mesh)
        scene.collection.objects.link(loop)
        done = solver.fasten(loop.name, left.name, bend=True)
        drawn = points(loop)
        k = math.radians(25)
        # 1 mm above the cloth, on the piece that is under each column.
        miss = None
        if len(drawn) == 18:
            want = np.c_[us * math.cos(k) + 4.0, -np.abs(us) * math.sin(k)]
            got = drawn[:9][:, [0, 2]]
            miss = round(float(np.linalg.norm(got - want, axis=1).max()), 4)
        over[case] = [done["across"], done["off_cloth"], len(drawn), miss]
        ops.release(loop)
    mcp_check(result, "S_goes_on_over_a_seam",
              all(over[c] == [["R_" + c], 0, 18, over[c][3]] and over[c][3] is not None and over[c][3] <= 0.0015
                  for c in ("plain", "turned", "mirrored", "faces"))
              and over["unsewn"][:3] == [[], 8, 10], over)

    # A patch is sewn to the middle of a piece, which goes on under it. A tack over
    # the patch's edge lies straight on, however the piece below is drawn.
    # Flat cloth has no outside: it may lie on either side, but the same of both.
    def cloth(name, x0, y0, n, z, turn=0.0, mirror=1.0, reverse=False):
        flat = np.array([(x0 + 0.01 * c, y0 + 0.01 * r) for r in range(n + 1) for c in range(n + 1)])
        faces = [(r * (n + 1) + c, r * (n + 1) + c + 1, (r + 1) * (n + 1) + c + 1, (r + 1) * (n + 1) + c)
                 for r in range(n) for c in range(n)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(np.c_[flat + (6.0, 0.0), np.full(len(flat), z)].tolist(), [],
                         [f[::-1] for f in faces] if reverse else faces)
        c, s = math.cos(turn), math.sin(turn)
        uv = (flat * (1.0, mirror)) @ np.array([[c, s], [-s, c]])
        mesh.uv_layers.new(name="Pattern").uv.foreach_set(
            "vector", uv[[loop.vertex_index for loop in mesh.loops]].astype("f4").ravel())
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        seamed.add(obj.name)
        return obj

    patched = {}
    for case, how in (("plain", {}), ("turned", {"turn": 2.0}), ("mirrored", {"mirror": -1.0}),
                      ("faces", {"reverse": True}), ("both", {"mirror": -1.0, "reverse": True, "turn": 1.0})):
        ground = cloth("Ground_" + case, 0.0, 0.0, 12, 0.0, **how)
        patch = cloth("Patch_" + case, 0.03, 0.03, 5, 0.001)
        for name, x in (("left", 0), ("right", 5)):
            solver.sew_seam(patch.name, ", ".join(str(r * 6 + x) for r in range(6)), ground.name,
                            ", ".join(str((r + 3) * 13 + 3 + x) for r in range(6)), name=case + " " + name)
        mesh = bpy.data.meshes.new("Tack_" + case)
        mesh.from_pydata([(0.026 + 0.001 * i, y, 0.0005) for y in (0.054, 0.056) for i in range(9)], [],
                         [(i, i + 1, i + 10, i + 9) for i in range(8)])
        tack = bpy.data.objects.new("Tack_" + case, mesh)
        scene.collection.objects.link(tack)
        done = solver.fasten(tack.name, patch.name, bend=True)
        drawn = points(tack)
        off = None
        if len(drawn) == 18:
            want = [(6.026 + 0.001 * i, y) for y in (0.054, 0.056) for i in range(9)]
            off = round(float(np.abs(drawn[:, :2] - want).max()), 4)
        patched[case] = [done["across"], len(drawn), off,
                         [round(float(z), 4) for z in (drawn[:, 2].min(), drawn[:, 2].max())]]
        ops.release(tack)
    mcp_check(result, "T_over_the_edge_of_a_patch",
              all(across == ["Ground_" + c] and off is not None and off < 2e-4 and abs(high - low - 0.001) < 2e-4
                  for c, (across, _count, off, (low, high)) in patched.items()), patched)

    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    # A pocket that gapes: the cloth goes on under it, at the same place of the pattern,
    # but a tack in its corner, flush with its mouth, lies on the pocket alone.
    ground = cloth("Ground_gapes", 0.0, 0.0, 12, 0.0)
    pocket = cloth("Pocket_gapes", 0.03, 0.03, 5, 0.001)
    for name, x in (("left", 0), ("right", 5)):
        solver.sew_seam(pocket.name, ", ".join(str(r * 6 + x) for r in range(6)), ground.name,
                        ", ".join(str((r + 3) * 13 + 3 + x) for r in range(6)), name="gapes " + name)
    for i in range(30, 36):
        pocket.data.vertices[i].co.z = 0.008
    pocket.data.update()
    solver.bar_tack(pocket.name, (0.032, 0.079), (0.04, 0.079), width=0.002, name="Mouth tack")
    tack = bpy.data.objects["Mouth tack"]
    top = BVHTree.FromPolygons([(pocket.matrix_world @ v.co)[:] for v in pocket.data.vertices],
                               [f.vertices[:] for f in pocket.data.polygons])
    far = [top.find_nearest(Vector(p))[3] for p in points(tack)]
    gapes = {"points": [len(far), len(tack.data.vertices)], "across": ops.described(tack)["across"], "far_mm": round(1e3 * max(far), 2)}
    mcp_check(result, "W_on_a_pocket_that_gapes",
              gapes["points"][0] == gapes["points"][1] and gapes["far_mm"] < 0.6, gapes)

    # Cloth in sharp folds, as a pocket under load. The smooth surface is further from
    # the folds than half its thickness, so its back is nearer to them than its front.
    folded = cloth("Folded", 0.0, 0.0, 12, 0.0)
    co = np.array([v.co[:] for v in folded.data.vertices])
    row = np.round((co[:, 0] - 6.0) / 0.01).astype(int)
    steep = math.radians(50)
    co[:, 0], co[:, 2] = 6.0 + 0.01 * math.cos(steep) * row, 0.01 * math.sin(steep) * (row % 2)
    folded.data.vertices.foreach_set("co", co.astype("f4").ravel())
    folded.data.update()
    shown = view_ops.add_finished_view(scene, [folded], smoothness=2, thickness=0.0009)["object"]
    sides = {}
    for inside in (False, True):
        line = solver.topstitch("Folded", path=[(0.015, 0.055), (0.105, 0.055)], length=0.003, gap=0.0002, thread=0.0004,
                                name="Folded row", inside=inside)
        bpy.context.view_layer.update()
        view = bpy.data.objects[shown].evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        tree = BVHTree.FromPolygons([v.co[:] for v in view.vertices], [f.vertices[:] for f in view.polygons])
        drawn = points(bpy.data.objects["Folded row"])
        middles = drawn.reshape(line["stitches"], -1, 3).mean(axis=1)
        # The folds are gentle after smoothing, so each side looks one way all along.
        up = [tree.find_nearest(Vector(m))[1].z for m in middles]
        sides[str(inside)] = [line["stitches"], round(min(up), 2), round(max(up), 2)]
        # As one surface without a thickness, it is the only place for both.
        look = bpy.data.objects[shown].ppf_finished
        look.thickness = 0.0
        bpy.context.view_layer.update()
        view = bpy.data.objects[shown].evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        tree = BVHTree.FromPolygons([v.co[:] for v in view.vertices], [f.vertices[:] for f in view.polygons])
        middles = points(bpy.data.objects["Folded row"]).reshape(line["stitches"], -1, 3).mean(axis=1)
        sides[str(inside)].append(round(1e3 * max(tree.find_nearest(Vector(m))[3] for m in middles), 2))
        look.thickness = 0.0009
        ops.release(bpy.data.objects["Folded row"])
    mcp_check(result, "U_in_a_sharp_fold_on_its_own_side",
              all(count >= 25 and low * high > 0.0 and off_mm < 0.3 for count, low, high, off_mm in sides.values())
              and sides["True"][1] * sides["False"][1] < 0.0, sides)

    # Handmade, a look of the finished view. The first row runs half a millimeter from the edge.
    cloth("Sewn", 0.0, 0.0, 12, 0.0)
    shown = view_ops.add_finished_view(scene, [bpy.data.objects["Sewn"]], smoothness=1, thickness=0.0009)["object"]
    solver.topstitch("Sewn", path=[(0.005, 0.0005), (0.115, 0.0005)], name="Edge row")
    solver.bar_tack("Sewn", (0.03, 0.04), (0.04, 0.04), name="Tack bar")
    round_one, plate = button("Round one", 0.005), button("Square one", 0.005)
    corners = np.array([v.co[:] for v in plate.data.vertices])
    reach = np.maximum(np.abs(corners[:, 0]), np.abs(corners[:, 1]))[:, None]
    corners[:, :2] *= 0.005 / reach                             # the round one drawn out to a square
    plate.data.vertices.foreach_set("co", corners.astype("f4").ravel())
    solver.fasten("Round one", "Sewn", at=(0.06, 0.06))
    solver.fasten("Square one", "Sewn", at=(0.09, 0.06))
    names = ("Edge row", "Tack bar", "Round one", "Square one")

    def all_points():
        bpy.context.view_layer.update()
        return {n: points(bpy.data.objects[n]) for n in names}
    look = bpy.data.objects[shown].ppf_finished
    before = all_points()
    look.handmade = 1.0
    by_hand = all_points()
    low, faces_to, x_to = pose(round_one)
    look.handmade = 0.0
    again = all_points()
    low0, faces0, x0 = pose(round_one)
    look.handmade = 1.0
    twice = all_points()
    angle = lambda one, other: math.degrees(math.acos(min(1.0, float(np.dot(one, other)))))
    far = {n: round(1e3 * float(np.linalg.norm(by_hand[n] - before[n], axis=1).max()), 3) if len(by_hand[n]) == len(before[n]) else None
           for n in names}
    told = {"moved_mm": far, "turned": round(angle(x_to, x0), 1), "tilted": round(angle(faces_to, faces0), 1),
            "middle_mm": round(1e3 * float(np.linalg.norm(low - low0)), 3),
            "sunk_mm": round(1e3 * float(((by_hand["Round one"] - low0) @ faces0).min()), 4),
            "same_at_0": all(np.array_equal(again[n], before[n]) for n in names),
            "same_again": all(np.array_equal(twice[n], by_hand[n]) for n in names)}
    told["tool"] = call("add_finished_view", objects="Sewn", handmade=0.25)["status"]
    told["kept"] = round(bpy.data.objects[shown].ppf_finished.handmade, 3) if shown in bpy.data.objects else None
    told["beyond"] = [call("add_finished_view", objects="Sewn", handmade=1.5)["status"],
                      refuses(lambda: solver.add_finished_view("Sewn", handmade=-0.1)) != ""]
    mcp_check(result, "V_handmade",
              told["same_at_0"] and told["same_again"] and far["Edge row"] is not None and 0.3 < far["Edge row"] < 3.0
              and far["Tack bar"] == 0.0 and far["Square one"] == 0.0
              and 0.5 < told["turned"] < 50.0 and 0.0 < told["tilted"] < 15.0 and told["middle_mm"] < 1.5 and told["sunk_mm"] > -0.02
              and told["tool"] == "success" and told["kept"] == 0.25 and told["beyond"] == ["error", True], told)

    # A buttonhole along v, with an eye, and one of a shirt.
    y = {"told": solver.buttonhole("Sewn", (0.1, 0.03), (0.1, 0.055), name="Hole", inside=False)}
    y["shirt"] = call("buttonhole", piece="Sewn", a=[0.02, 0.09], b=[0.035, 0.09], eye=False, width=0.001, thread=0.00025)["status"]
    hole = bpy.data.objects["Hole"]
    bpy.context.view_layer.update()
    look = view_ops.finished_view(scene, bpy.data.objects["Sewn"]).ppf_finished
    look.handmade = 0.0
    bpy.context.view_layer.update()
    made = points(hole)
    slots = np.empty(len(hole.data.polygons), dtype=np.int32)
    hole.data.polygons.foreach_get("material_index", slots)
    y["dark"] = [int((slots == 1).sum()) > 20, hole.data.materials[1].name]
    y["high_mm"] = [round(1e3 * float(x), 3) for x in (made[:, 2].min(), made[:, 2].max())]
    look.handmade = 1.0
    bpy.context.view_layer.update()
    y["by_hand_mm"] = round(1e3 * float(np.linalg.norm(points(hole) - made, axis=1).max()), 3)
    look.handmade = 0.0
    bpy.context.view_layer.update()
    y["same_at_0"] = np.array_equal(points(hole), made)
    faces = len(hole.data.polygons)
    solver.buttonhole("Sewn", (0.1, 0.03), (0.1, 0.05), name="Hole")
    y["again"] = [len(hole.data.polygons) < faces, sum(o.name.startswith("Hole") for o in bpy.data.objects)]
    y["refused"] = [refuses(lambda: solver.buttonhole("Sewn", (0.1, 0.03), (0.1, 0.035))),
                    refuses(lambda: solver.buttonhole("Sewn", (0.001, 0.03), (0.001, 0.06))),
                    refuses(lambda: solver.buttonhole("Sewn", (0.1, 0.03), (0.1, 0.06), name="Edge row")),
                    refuses(lambda: solver.topstitch("Sewn", path=[(0.02, 0.02), (0.06, 0.02)], name="Hole"))]
    mcp_check(result, "Y_buttonhole",
              y["told"]["length"] == 0.025 and y["shirt"] == "success" and y["dark"] == [True, "Buttonhole Slit"]
              and y["high_mm"][1] - y["high_mm"][0] < 1.0 and 0.05 < y["by_hand_mm"] < 1.0 and y["same_at_0"]
              and y["again"] == [True, 1] and all(y["refused"]), y)

    # Where the row draws the cloth in, read as a material does: the place on the view, then the image.
    from importlib import import_module
    dent_ops = import_module(ops.__package__ + ".dent_ops")
    group = bpy.data.node_groups.get(dent_ops.NAME)
    painted = lambda: next((i for i in bpy.data.images if i.get(dent_ops.MARK)), None)
    w = {"group_is_there": group is not None, "unused_paints_nothing": painted() is None}
    paint = bpy.data.materials.new("Dented")
    paint.use_nodes = True
    node = paint.node_tree.nodes.new("ShaderNodeGroup")
    node.node_tree = group
    shader = next(n for n in paint.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    paint.node_tree.links.new(node.outputs[0], shader.inputs["Normal"])
    bpy.data.objects["Sewn"].data.materials.append(paint)
    solver.add_finished_view("Sewn", handmade=0.0, stitch_dents=0.5)

    def depth():
        # Per corner of the view: how deep the image is there, and where on the pattern, in meters.
        image, view = painted(), view_ops.finished_view(scene, bpy.data.objects["Sewn"])
        side = image.size[0]
        pixels = np.empty(4 * side * side, dtype="f4")
        image.pixels.foreach_get(pixels)
        shown = view.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        place, uv = (np.empty(2 * len(shown.loops), dtype="f4") for _ in range(2))
        shown.attributes[dent_ops.PLACE].data.foreach_get("vector", place)
        shown.uv_layers.active.data.foreach_get("uv", uv)
        at = np.clip((place.reshape(-1, 2) * side).astype(int), 0, side - 1)
        return pixels.reshape(side, side, 4)[at[:, 1], at[:, 0], 0], uv.reshape(-1, 2) * per_view

    per_view = 1.0 / ops.pattern_per_meter(scene, bpy.data.objects["Sewn"])
    first = painted()
    w["image"] = first is not None
    if first is not None:
        deep, spots = depth()
        off_row = np.abs(spots[:, 1] - 0.0005)
        along = (spots[:, 0] > 0.006) & (spots[:, 0] < 0.114)
        clear = (off_row > 0.002) & (np.hypot(np.clip(spots[:, 0], 0.03, 0.04) - spots[:, 0], spots[:, 1] - 0.04) > 0.0035)
        w.update(on_row=round(float(deep[along & (off_row < 0.0006)].min()), 3), off=round(float(deep[clear].max()), 3),
                 of=[int((along & (off_row < 0.0006)).sum()), int(clear.sum())], packed=first.packed_file is not None)
        stamp = first.session_uid
        solver.add_finished_view("Sewn")
        w["same_not_painted"] = painted().session_uid == stamp
        solver.topstitch("Sewn", path=[(0.005, 0.1), (0.115, 0.1)], name="Late row")
        w["late_row_painted"] = painted().session_uid != stamp
        deep, spots = depth()
        w["late_row"] = round(float(deep[along & (np.abs(spots[:, 1] - 0.1) < 0.0006)].min(initial=9.0)), 3)
    step = lambda: view_ops.finished_view(scene, bpy.data.objects["Sewn"]).modifiers[dent_ops.NAME].show_render
    w["step"] = [step()]
    node.node_tree = None
    dent_ops.paint()
    w["step"] += [step(), painted() is None]
    node.node_tree = group
    dent_ops.paint()
    w["step"] += [step(), painted() is not None]
    w["kept"] = round(view_ops.finished_view(scene, bpy.data.objects["Sewn"]).ppf_finished.stitch_dents, 3)
    w["beyond"] = call("add_finished_view", objects="Sewn", stitch_dents=1.5)["status"]
    solver.remove_finished_view()
    w["gone"] = painted() is None and not any(n.bl_idname == "ShaderNodeTexImage" for n in group.nodes) and len(node.inputs) == 1
    mcp_check(result, "X_stitch_dents",
              w["group_is_there"] and w["unused_paints_nothing"] and w["image"] and w["on_row"] > 0.2 and w["off"] < 0.02
              and w["packed"] and w["same_not_painted"] and w["late_row_painted"] and 0.2 < w["late_row"] < 9.0
              and w["step"] == [True, False, True, True, True] and w["kept"] == 0.5 and w["beyond"] == "error" and w["gone"], w)

    bpy.ops.ed.undo_push(message="before")
    solver.fasten("B4", "Cloth", at=0)
    bpy.ops.ed.undo_push(message="fastened")
    bpy.ops.ed.undo()
    j = {"undone": ops.modifier(bpy.data.objects["B4"]) is None}
    bpy.ops.ed.redo()
    j["redone"] = ops.modifier(bpy.data.objects["B4"]) is not None
    path = os.path.join(tempfile.mkdtemp(), "fastened.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    for obj in list(bpy.data.objects):
        ops.release(obj)
    j["groups"] = [g.name for g in bpy.data.node_groups if ops.MARK in g]
    with bpy.data.libraries.load(path) as (there, into):
        into.scenes = there.scenes[:1]
    opened = into.scenes[0]
    j["opened"] = sorted((o.name.split(".")[0], p.name.split(".")[0]) for o, p in ops.fastened(opened) if o.name.startswith(("B1", "B4")))
    mcp_check(result, "J_undone_released_and_opened",
              j["undone"] and j["redone"] and j["groups"] == [] and j["opened"] == [("B1", "Cloth"), ("B4", "Cloth")], j)

    # A press beside the 3D view while Fasten runs ends it and reaches the button.
    from types import SimpleNamespace as NS

    cls = ops.OBJECT_OT_TailorFasten
    done = []
    Fake = type("Fake", (), {"modal": cls.modal, "_beside": cls._beside, "_hover": cls._hover, "_nodes": None})
    op = Fake()
    op._leave = lambda: done.append("left")
    op._put_back = lambda context: done.append("put back")
    op._follow = lambda context, event: done.append("followed") or False
    op._workspace = NS(status_text_set=lambda text: None)
    op.report = lambda level, text: done.append("asked")
    region = lambda kind, x, width: NS(type=kind, x=x, y=0, width=width, height=600)
    op._area = NS(x=0, y=0, width=1000, height=600, regions=[region("WINDOW", 0, 1000), region("UI", 700, 300)])
    event = lambda kind, x, value="PRESS": NS(type=kind, value=value, mouse_x=x, mouse_y=100, ascii="")
    took = {}
    for case, kind, x in (("move_sidebar", "MOUSEMOVE", 800), ("press_cloth", "LEFTMOUSE", 100),
                          ("press_sidebar", "LEFTMOUSE", 800), ("press_elsewhere", "LEFTMOUSE", 1500)):
        done.clear()
        took[case] = [sorted(op.modal(None, event(kind, x))), list(done)]
    mcp_check(result, "P_a_press_beside_the_view_reaches_the_button",
              took["move_sidebar"] == [["PASS_THROUGH"], []]
              and took["press_cloth"] == [["RUNNING_MODAL"], ["followed", "asked"]]
              and took["press_sidebar"] == took["press_elsewhere"]
              == [["CANCELLED", "PASS_THROUGH"], ["left", "put back"]], took)

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 90.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
