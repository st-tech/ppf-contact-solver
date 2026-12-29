# File: scenarios/bl_refine_tailored.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Run in Passes on small tailored pieces: cut from a flat pattern, woven with
# Shear Ratio, Keeps Folds and Fold Share on, two of them welded along a curved
# edge, a third sewn on by stitches, and a fold line that meets the weld. A
# fourth starts pressed into a pleat, with a fifth welded on in a narrow wedge:
# there is no room for finer triangles beside the pleat's fold and that weld.
#
#   A. the_passes_finish: every pass solves, which it does not when a refined
#      piece starts with triangles too close, and the triangles grew.
#   B. the_pattern_is_carried: every edge of the finer pieces is as long in the
#      pattern as on the piece, which starts flat, and the pattern has the
#      same area. An added point of a curved edge lies on the pattern's own
#      outline, which is straight between the first points.
#   C. the_weld_keeps_its_pairs: both sides are cut, and alike, meet at the start and
#      are together in the last frame.
#   D. stitches_and_fold_line: the stitched seam holds, and the fold line runs
#      along edges, as long as it was and at its angle.
#   E. the_dart_closes: a seam within one piece. Both legs are cut, each
#      where it needs it, meet at the tip and are as long as they were. In the
#      last frame they lie together, compared at equal ways along them.
#   F. the_welded_dart_stays_shut: a slit whose legs start together, in another
#      piece. Its legs are cut alike.
#   G. restore: pieces, seams and fold line are as they were.
#   H. the_seam_welds_once_closed: a sixth piece starts apart on a When Closed
#      seam. Both sides are cut alike, and are one in the last frame.
#   I. the_finished_view_follows: after the passes, and after the restore, it
#      is of the meshes the pieces have now: every seam point known, the cloth
#      as thick as set, its look, firm piece and hiding kept. A button and a row of
#      thread stay on the cloth.
#
# Kept small, since CI runs it.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_the_passes_finish",
    "B_the_pattern_is_carried",
    "C_the_weld_keeps_its_pairs",
    "D_stitches_and_fold_line",
    "E_the_dart_closes",
    "F_the_welded_dart_stays_shut",
    "G_restore",
    "H_the_seam_welds_once_closed",
    "I_the_finished_view_follows",
)

_DRIVER_BODY = r"""
import math

import numpy as np

PROJECT = "refine_tailored"
FRAMES = 10  # the least Frame Count takes
N, TALL, MORE = 4, 0.4, 6
W = N + 1
try:
    dh = DriverHelpers(pkg, result)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)

    def curve(y):
        return 0.4 + 0.08 * math.sin(math.pi * y / TALL)

    def piece(name, start, end, dart=None):
        rows = [k * TALL / N for k in range(W)]
        at = [(start(y) + i / N * (end(y) - start(y)), y, 0.0) for y in rows for i in range(W)]
        faces = [[k * W + i, k * W + i + 1, (k + 1) * W + i + 1, (k + 1) * W + i] for k in range(N) for i in range(N)]
        if dart is not None:
            # The middle column is cut open up to the middle row, to *dart* on either side.
            for k in range(2):
                x, y, _z = at[k * W + 2]
                at.append((x + dart * (2 - k) / 2, y, 0.0))
                at[k * W + 2] = (x - dart * (2 - k) / 2, y, 0.0)
            for q, face in enumerate(faces):
                if q % N >= 2:
                    faces[q] = [W * W + v // W if v in (2, W + 2) else v for v in face]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(at, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        layer = mesh.uv_layers.new(name="Pattern")
        for loop in mesh.loops:
            layer.uv[loop.index].vector = at[loop.vertex_index][:2]
        return obj

    front = piece("Front", lambda y: 0.0, curve)
    back = piece("Back", curve, lambda y: 0.8, dart=0.0)
    cuff = piece("Cuff", lambda y: 0.81, lambda y: 1.1, dart=0.02)

    def pressed(name, turns):
        # A strip along x that turns back at the columns *turns*, 3 degrees open.
        x, z, way, at = [0.0], [0.0], 0.0, []
        for i in range(N):
            way += math.radians(177.0) if i in turns else 0.0
            x.append(x[-1] + 0.05 * math.cos(way))
            z.append(z[-1] + 0.05 * math.sin(way))
        obj = piece(name, lambda y: 0.0, lambda y: 0.2)
        for k in range(W):
            for i in range(W):
                obj.data.vertices[k * W + i].co = (x[i], 1.0 + k * TALL / N, z[i])
        obj.data.update()
        return obj

    pleat = pressed("Pleat", (2,))
    wedge = pressed("Wedge", ())
    for vertex in wedge.data.vertices:
        # Under the pleat, from the same edge, facing down: on around the weld.
        way = 0.2 - vertex.co.x
        vertex.co.x, vertex.co.z = way * math.cos(math.radians(3.0)), -way * math.sin(math.radians(3.0))
    cap = piece("Cap", lambda y: 1.105, lambda y: 1.3)
    pieces = (front, back, cuff, pleat, wedge, cap)
    first, last = [k * W for k in range(W)], [k * W + N for k in range(W)]
    front.vertex_groups.new(name="Held").add(first, 1.0, "REPLACE")
    dh.save_blend(PROBE_DIR, "refine_tailored.blend")
    dh.configure_state(project_name=PROJECT, frame_count=FRAMES, frame_rate=25, gravity=(0.0, 0.0, -9.8))
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name=PROJECT)
    solver = mod("ops.api").solver
    cloth = solver.create_group("Cloth", type="SHELL")
    cloth.add(*(obj.name for obj in pieces)).create_pin("Front", "Held")
    for key, value in (("enable_shear_ratio", True), ("shear_ratio", 0.05), ("enable_bend_plasticity", True),
                       ("keep_folds", True), ("fold_share", 0.5), ("use_group_bounding_box_diagonal", False), ("contact_gap", 0.001),
                       ("contact_offset", 0.0005)):
        setattr(cloth.param, key, value)
    for obj in pieces:
        solver.set_rest_shape_source(group_uuid=cloth.uuid, object_name=obj.name,
                                     source="UV_PATTERN", pattern_uv_map="Pattern")
    must("sew_seam", object_a="Front", vertices_a=last, object_b="Back", vertices_b=first, welded=True)
    must("sew_seam", object_a="Back", vertices_a=last, object_b="Cuff", vertices_b=first)
    must("sew_seam", object_a="Pleat", vertices_a=first, object_b="Wedge", vertices_b=last, welded=True)
    must("sew_seam", object_a="Cuff", vertices_a=last, object_b="Cap", vertices_b=first, weld_when_closed=True)
    legs = [2 * W + 2, W + 2, 2], [2 * W + 2, W * W + 1, W * W]
    must("sew_seam", object_a="Cuff", vertices_a=legs[0], object_b="Cuff", vertices_b=legs[1])
    must("sew_seam", object_a="Back", vertices_a=legs[0], object_b="Back", vertices_b=legs[1], welded=True)
    must("set_fold_lines", group_uuid=cloth.uuid, object_name="Back", runs=[[2 * W + i for i in range(W)]], angle=60.0)
    state = mod("models.groups").get_addon_data(bpy.context.scene).state
    read_pattern = mod("core.pattern").read_pattern

    def points(obj):
        out = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
        obj.data.vertices.foreach_get("co", out)
        return out.reshape(-1, 3).astype(np.float64)

    def seams():
        return {p.object_a + "/" + p.object_b: json.loads(p.seams_json)[0] for p in state.merge_pairs}

    def fold():
        return must("list_fold_lines", group_uuid=cloth.uuid, object_name="Back")

    def area(at, tri):
        a, b, c = (at[tri[:, k], :2] for k in range(3))
        return 0.5 * float(np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]).sum())

    def length(at, run):
        return float(np.linalg.norm(np.diff(at[run], axis=0), axis=1).sum())

    def frames(obj):
        path = dh.find_pc2_for(obj)
        return np.array(dh.read_pc2(path), dtype=np.float64) if path else np.empty((0, 0, 3))

    coarse = {obj.name: points(obj) for obj in pieces}
    areas = {obj.name: area(*read_pattern(obj, "Pattern", 1.0)) for obj in pieces}
    before = (seams(), fold(), [obj.data for obj in pieces])

    views, mod_fasten = mod("mesh_ops.finished_ops"), mod("mesh_ops.fasten_ops")
    must("add_finished_view", objects=["Front"], thickness=0.004, smoothness=0, seam_lines=True, firm=["Back"])
    views.finished_view(bpy.context.scene, front).hide_viewport = True

    bpy.ops.mesh.primitive_cube_add(size=0.004)
    button = bpy.context.object
    button.name = "Button"
    must("fasten", object_name="Button", piece="Front", vertex=2 * W + 2)
    thread = bpy.data.objects[must("topstitch", piece="Front", path=[[0.1, 0.1], [0.3, 0.1]], name="Thread")["object"]]

    def off_cloth(obj):
        # How far the farthest point of *obj* is from the piece Front, as drawn.
        graph = bpy.context.evaluated_depsgraph_get()
        cloth_, trim = front.evaluated_get(graph), obj.evaluated_get(graph)
        into = cloth_.matrix_world.inverted() @ trim.matrix_world
        found = [cloth_.closest_point_on_mesh(into @ v.co) for v in trim.data.vertices]
        return max((hit[1] - into @ v.co).length for hit, v in zip(found, trim.data.vertices)) if found else None

    def shown():
        # What a render of the view of Front reads, with its hiding taken off for it.
        scene = bpy.context.scene
        view = views.finished_view(scene, front)
        out = {"views": len(views.finished_views(scene)), "problem": views.view_problem(scene, view),
               "hidden": view.hide_viewport, "firm": views.firm_pieces(scene, view),
               "look": [round(view.ppf_finished.thickness, 5), view.ppf_finished.smoothness, view.ppf_finished.seam_lines]}
        number = np.empty(len(view.data.vertices), dtype=np.int32)
        view.data.attributes[views._POINT].data.foreach_get("value", number)
        at = 0
        known = {}
        for obj, *_counts in views._viewed(view):
            known[obj.name] = set(np.flatnonzero(number[at:at + len(obj.data.vertices)] > 0).tolist())
            at += len(obj.data.vertices)
        held = seams()["Front/Back"]
        out["points"] = [len(number), at]
        out["seam_known"] = known["Front"] == set(held["a"]) and set(held["b"]) <= known["Back"]
        view.hide_viewport = False
        # These two are for the render only, as long as no edge is turned.
        turned = [view.modifiers[name] for name in ("Turned Sides", "Turned Rim")]
        was = [mod.show_viewport for mod in turned]
        for mod in turned:
            mod.show_viewport = mod.show_render
        bpy.context.view_layer.update()
        drawn = view.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        half = drawn.attributes.get(views._HALF)
        values = np.zeros(len(half.data) if half else 1, dtype=np.float32)
        if half:
            half.data.foreach_get("value", values)
        out["drawn"], out["half"] = len(drawn.vertices), [float(values.min()), float(values.max())]
        out["off_cloth"] = [off_cloth(button), off_cloth(thread)]
        out["thread_on_view"] = mod_fasten.setting(thread, "View") == view
        for mod, on in zip(turned, was):
            mod.show_viewport = on
        view.hide_viewport = True
        good = (out["views"] == 1 and out["problem"] == "" and out["hidden"] and out["firm"] == ["Back"]
                and out["look"] == [0.004, 0, True] and out["points"][0] == at and out["seam_known"] and out["half"][1] > 0.0015
                and out["thread_on_view"] and all(d is not None and d < 0.01 for d in out["off_cloth"]))
        return good, out

    def session():
        first_view = shown()
        state.run_passes, state.run_max_increase = 2, float(MORE)
        state.sew_first_frames = 5  # a seam that welds once closed asks for it
        bpy.ops.object.run_shell_passes()
        waited = 0.0
        while waited < 150.0:
            done = must("get_remote_status")["passes"]
            if done["state"] != "RUNNING":
                break
            waited += 0.1
            yield 0.1
        moved = {obj.name: frames(obj) for obj in pieces}
        now = sum(len(obj.data.polygons) for obj in pieces)
        fits = all(moved[obj.name].shape[:2] == (FRAMES, len(obj.data.vertices)) for obj in pieces)
        record("A_the_passes_finish", done["state"] == "FINISHED" and fits and 12 * N * N < now <= 12 * N * N * MORE
               and len(pleat.data.polygons) > 2 * N * N,
               {"status": done, "triangles": now, "pleat": len(pleat.data.polygons)})

        worst, drift = 0.0, 0.0
        for obj in pieces:
            at, tri = read_pattern(obj, "Pattern", 1.0)
            at = np.asarray(at, dtype=np.float64)
            edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
            flat, put = (np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1) for x in (at, points(obj)))
            worst = max(worst, float(np.abs(flat - put).max()))
            drift = max(drift, abs(area(at, tri) - areas[obj.name]))
        record("B_the_pattern_is_carried", worst < 1e-5 and drift < 1e-5, {"edge": worst, "area": drift})

        finer_view = shown()
        held = seams()
        weld, stitched = held["Front/Back"], held["Back/Cuff"]
        a, b = weld["a"], weld["b"][::-1] if weld["reverse"] else weld["b"]
        alike = len(a) == len(b)
        start = float(np.abs(points(front)[a] - points(back)[b]).max()) if alike else None
        end = float(np.abs(moved["Front"][-1][a] - moved["Back"][-1][b]).max()) if alike and fits else None
        record("C_the_weld_keeps_its_pairs",
               alike and len(a) > W and start < 1e-6 and end is not None and end < 1e-5 and weld.get("welded"),
               {"a": a, "b": b, "start": start, "end": end})

        closing = held["Cuff/Cap"]
        a, b = closing["a"], closing["b"][::-1] if closing["reverse"] else closing["b"]
        alike = len(a) == len(b)
        apart = np.linalg.norm(moved["Cuff"][:, a] - moved["Cap"][:, b], axis=2).max(axis=1) if alike and fits else None
        record("H_the_seam_welds_once_closed",
               apart is not None and len(a) > W and closing.get("joins") and not closing.get("welded")
               and apart[0] > 0.004 and apart[-1] < 1e-5,
               {"a": a, "b": b, "apart": None if apart is None else apart.tolist()})

        line = fold()["lines"][0]
        run = line["vertices"]
        sides = {frozenset(e.vertices) for e in back.data.edges}
        old = before[1]["lines"][0]
        kept = abs(length(points(back), run) - length(coarse["Back"], old["vertices"]))
        gap = max(float(np.linalg.norm(moved["Back"][-1][stitched["a"][i]] - moved["Cuff"][-1][stitched["b"][i]]))
                  for i in (0, -1)) if fits else None
        record("D_stitches_and_fold_line",
               len(fold()["lines"]) == 1 and fold().get("problem") is None and abs(line["angle"] - old["angle"]) < 1e-3
               and all(frozenset(p) in sides for p in zip(run, run[1:])) and kept < 1e-5
               and gap is not None and gap < 0.02,
               {"line": line, "was": old, "gap": gap, "on_line": len(run), "stitched": stitched})

        slit = held["Back/Back"]
        slit_runs = slit["a"], slit["b"]
        shut = float(np.abs(moved["Back"][-1][slit_runs[0]] - moved["Back"][-1][slit_runs[1]]).max()) if (
            fits and len(slit_runs[0]) == len(slit_runs[1])) else None
        alone = {frozenset(e.vertices) for e in back.data.edges}
        record("F_the_welded_dart_stays_shut",
               shut is not None and shut < 1e-5 and len(slit_runs[0]) > 3 and all(
                   frozenset(p) in alone for run in slit_runs for p in zip(run, run[1:])),
               {"legs": slit_runs, "apart": shut})

        dart = held["Cuff/Cuff"]
        at, _tri = read_pattern(cuff, "Pattern", 1.0)
        sides = {frozenset(e.vertices) for e in cuff.data.edges}
        runs = dart["a"], dart["b"]
        long = [abs(length(at, run) - length(coarse["Cuff"], leg)) for run, leg in zip(runs, legs)]
        apart = None
        if fits:
            ways = np.linspace(0.0, 1.0, 21)
            lie = []
            for run in runs:
                way = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(at[run], axis=0), axis=1))])
                lie.append(np.stack([np.interp(ways, way / way[-1], moved["Cuff"][-1][run][:, k]) for k in range(3)], axis=1))
            apart = float(np.linalg.norm(lie[0] - lie[1], axis=1).max())
        record("E_the_dart_closes",
               min(len(run) for run in runs) > 3 and runs[0][0] == runs[1][0] == legs[0][0] and max(long) < 1e-5
               and all(frozenset(p) in sides for run in runs for p in zip(run, run[1:]))
               and apart is not None and apart < 0.01,
               {"legs": runs, "longer": long, "apart": apart})

        must("restore_original_meshes")
        same = all(np.array_equal(points(obj), coarse[obj.name]) for obj in pieces)
        record("G_restore", same and (seams(), fold(), [obj.data for obj in pieces]) == before,
               {"same": same, "seams": seams()})
        last_view = shown()
        record("I_the_finished_view_follows",
               first_view[0] and finer_view[0] and last_view[0]
               and finer_view[1]["points"][0] > first_view[1]["points"][0] == last_view[1]["points"][0],
               {"first": first_view, "finer": finer_view, "restored": last_view})
    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=180.0)
