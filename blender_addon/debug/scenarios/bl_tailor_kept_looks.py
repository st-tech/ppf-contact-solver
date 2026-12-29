# File: scenarios/bl_tailor_kept_looks.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What is worked out once for the same inputs, and again when one changes.
#
#   A. the_same_body_and_opening_are_measured_once: check_start_pose lays no
#      tape again for the same body and waist; a changed body or waist is
#      measured, and the answer follows it.
#   B. a_turned_edge_makes_no_facing_again: a turned edge leaves every piece's
#      facing as made and shows at once in the view; paint or a moved vertex on
#      one piece makes that piece's again. Each view equals one made anew.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
# Nothing is sent to a server.
BACKENDS = ("real",)

_CHECKS = (
    "A_the_same_body_and_opening_are_measured_once",
    "B_a_turned_edge_makes_no_facing_again",
)

_DRIVER_BODY = r"""
import math

import numpy as np

WAIST, HIP, WAIST_Z, HIP_Z = 0.10, 0.16, 1.0, 0.8
SIDES, ROWS = 12, 10


def link(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


def figure():
    # Narrow at the waist, straight below the hip.
    levels = [(0.0, HIP), (HIP_Z, HIP), (WAIST_Z, WAIST), (1.1, 0.12), (1.5, 0.12)]
    n = 48
    verts = [(ra * math.cos(2 * math.pi * k / n), ra * math.sin(2 * math.pi * k / n), z) for z, ra in levels for k in range(n)]
    faces = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k)
             for i in range(len(levels) - 1) for k in range(n)]
    faces += [tuple(range(n))[::-1], tuple(range((len(levels) - 1) * n, len(levels) * n))]
    return link("Figure", verts, faces)


def half(name, side, waist, apart=0.0015):
    # Half a skirt, from its waist down to its hem.
    verts = []
    for i in range(ROWS + 1):
        z = WAIST_Z - 0.4 * i / ROWS
        ra = waist + 0.10 * min(1.0, i / 4)
        for k in range(SIDES + 1):
            t = math.pi * k / SIDES
            verts.append((side * ra * math.cos(t), side * (ra * math.sin(t) + apart / 2), z))
    at = lambda i, k: i * (SIDES + 1) + k
    faces = [(at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)) for i in range(ROWS) for k in range(SIDES)]
    return link(name, verts, faces)


TOP = list(range(SIDES + 1))
HEM = [ROWS * (SIDES + 1) + k for k in range(SIDES + 1)]
RIGHT = [i * (SIDES + 1) for i in range(ROWS + 1)]
LEFT = [i * (SIDES + 1) + SIDES for i in range(ROWS + 1)]


def skirt(waist, apart=0.0015):
    for name in ("Front", "Back"):
        obj = bpy.data.objects.get(name)
        if obj is not None:
            cloth.remove(name)
            bpy.data.objects.remove(obj)
    pair = half("Front", 1, waist, apart), half("Back", -1, waist, apart)
    for obj in pair:
        cloth.add(obj.name)
    bpy.context.view_layer.update()
    solver.sew_seam("Front", RIGHT, "Back", LEFT, weld=True)
    solver.sew_seam("Front", LEFT, "Back", RIGHT, weld=True)
    return pair


try:
    dh = DriverHelpers(pkg, result)
    hold, girth, finished = mod("mesh_ops.hold_ops"), mod("core.girth"), mod("core.finished")
    finished_ops = mod("mesh_ops.finished_ops")
    solver, scene = dh.api.solver, bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    dh.save_blend(PROBE_DIR, "kept.blend")
    dh.configure_state(project_name="kept", frame_count=30)
    body = figure()
    still = solver.create_group("Body", "STATIC")
    still.add("Figure")
    cloth = solver.create_group("Cloth", "SHELL")
    skirt(0.12)

    heights = [0]
    real_girth = girth._girth

    def counted(*args):
        heights[0] += 1
        return real_girth(*args)

    girth._girth = counted

    def check():
        heights[0] = 0
        reply = must("check_start_pose")
        return [round(item["meters"], 4) for item in reply["slides"]], heights[0]

    first, again = check(), check()
    body.scale.x = body.scale.y = 0.97
    bpy.context.view_layer.update()
    thinner = check()
    skirt(0.14)
    wider = check()
    body.scale.x = body.scale.y = 1.0
    skirt(0.12)
    back = check()
    record("A_the_same_body_and_opening_are_measured_once",
           len(first[0]) == 1 and first[1] > 5 and again == (first[0], 0)
           and thinner[1] > 5 and thinner[0] != first[0] and wider[1] > 5 and wider[0] != thinner[0]
           and back[0] == first[0],
           {"first": first, "again": again, "thinner body": thinner, "wider skirt": wider, "back": back})
    girth._girth = real_girth

    # ----- B --------------------------------------------------------
    made = [0]
    real_evened = finished.evened

    def counted_evened(*args):
        made[0] += 1
        return real_evened(*args)

    finished.evened = counted_evened

    def paint(name, rows):
        obj = bpy.data.objects[name]
        group = obj.vertex_groups.get("Facing") or obj.vertex_groups.new(name="Facing")
        group.remove(list(range(len(obj.data.vertices))))
        group.add(list(range(rows * (SIDES + 1))), 1.0, "REPLACE")

    def view():
        # What a reader finds right after a call: the values kept in the view,
        # and the view as it is evaluated.
        obj = finished_ops.finished_view(scene)
        data = obj.data.attributes
        kept = []
        for name in ("ppf_facing", "ppf_to_turn", "ppf_turn_wide", "ppf_turn_layers"):
            values = np.empty(len(data[name].data), dtype=np.float32)
            data[name].data.foreach_get("value", values)
            kept.append(values)
        mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        return kept, co

    def same(a, b):
        return all(np.array_equal(x, y) for x, y in zip(a[0], b[0])) and np.array_equal(a[1], b[1])

    def anew():
        finished_ops._made.clear()
        finished_ops.update_look(scene)
        return view()

    lining = bpy.data.materials.new("Lining")
    for name in ("Front", "Back"):
        paint(name, 3)
    solver.add_finished_view(thickness=0.004, lining=lining.name, facing="Facing")
    built, plain = made[0], view()
    made[0] = 0
    solver.turn_edge("Front", HEM, width=0.03, layers=2.0)
    turned_made, turned = made[0], view()
    turned_right = same(turned, anew())
    made[0] = 0
    paint("Front", 5)
    finished_ops.update_look(scene)
    painted_made, painted = made[0], view()
    painted_right = same(painted, anew())
    made[0] = 0
    front = bpy.data.objects["Front"]
    for v in front.data.vertices:
        v.co.z *= 1.05
    front.data.update()
    finished_ops.update_look(scene)
    moved_made, moved = made[0], view()
    moved_right = same(moved, anew())
    record("B_a_turned_edge_makes_no_facing_again",
           built == 2 and turned_made == 0 and turned_right and not np.array_equal(turned[1], plain[1])
           and painted_made == 1 and painted_right and not np.array_equal(painted[0][0], turned[0][0])
           and moved_made == 1 and moved_right,
           {"made": [built, turned_made, painted_made, moved_made],
            "as made anew": [turned_right, painted_right, moved_right]})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=240.0)
