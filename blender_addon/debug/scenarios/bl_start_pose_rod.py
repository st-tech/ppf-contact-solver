# File: scenarios/bl_start_pose_rod.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# check_start_pose on Rod groups, held to the build's own answer: for each scene
# the check is asked, then the scene is built on the server. The sheet has one
# square hole, and the rods are meshes, a poly curve and Hair Curves.
#
#   A. clear: rods clear of everything are clean, build and run, and no rod is
#      left out of the check.
#   B. through_cloth: a segment through a triangle is reported and refused.
#   C. near_hole: a rod threading the hole 1.5 mm from its rim, its radius
#      2.2 mm, with both its ends far away, is too close. So are a poly curve
#      and Hair Curves there.
#   D. near_end: a rod ending 1.5 mm over the sheet is too close.
#   E. rod_rod: two rods, and one rod against itself, inside their two radii.
#   F. static: a rod through a Static object is refused; one 1.5 mm from it is
#      not, since the build keeps no distance from a collision mesh.
#   G. rigid: a rod 1.5 mm from a rigid body is too close.
#   H. short_segment: a segment no longer than the radius is refused.
#   I. allowed: a rod through the sheet under an allowing pin, and a rod wholly
#      pinned through a Static object, are clean and build.
#   J. rest_proximity: a pair inside the radius is clean and builds when a side
#      allows rest proximity.
#   K. marks: what was found is kept for the overlay until the curve changes.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True
BACKENDS = ("real",)
NOT_PARALLELIZABLE = True


_DRIVER_BODY = r"""
import traceback

import mathutils

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT_NAME = "<<PROJECT_NAME>>"


def rod(name, points, closed=False):
    mesh = bpy.data.meshes.new(name)
    edges = [(k, k + 1) for k in range(len(points) - 1)]
    if closed:
        edges.append((len(points) - 1, 0))
    mesh.from_pydata(points, edges, [])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def place(obj, points):
    for vertex, co in zip(obj.data.vertices, points):
        vertex.co = co
    obj.data.update()
    bpy.context.view_layer.update()


def upright(x, y=0.0625, top=0.05, bottom=-0.05):
    return [(x, y, top), (x, y, bottom)]


def try_build(label):
    try:
        data_bytes, param_bytes = dh.encode_payload()
        dh.build_and_wait(data_bytes, param_bytes, message="start-rod:" + label, timeout=240.0)
    except (RuntimeError, ValueError) as error:
        return False, str(error)
    return True, ""


def pairs(rows):
    return sorted(sorted((row["a"], row["b"])) for row in rows)


try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 4

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=1.0)
    sheet = bpy.context.object
    sheet.name = "Sheet"
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(sheet.data)
    hole = [f for f in bm.faces if (f.calc_center_median() - mathutils.Vector((0.0625, 0.0625, 0.0))).length < 0.01]
    assert len(hole) == 1, len(hole)
    bmesh.ops.delete(bm, geom=hole, context="FACES_ONLY")
    bm.to_mesh(sheet.data)
    bm.free()
    bpy.ops.mesh.primitive_cube_add(size=0.4, location=(0.0, 0.0, -1.0))
    figure = bpy.context.object
    figure.name = "Figure"
    bpy.ops.mesh.primitive_cube_add(size=0.2, location=(0.0, 0.0, 1.0))
    body = bpy.context.object
    body.name = "Body"

    CLEAR = upright(0.03)
    AWAY = [(2.0, 0.0, 0.0), (2.1, 0.0, 0.0), (2.2, 0.0, 0.0)]
    LOOP = [(3.0, 0.0, 0.0), (3.1, 0.0, 0.0), (3.1, 0.05, 0.0), (3.05, 0.05, 0.05), (3.05, -0.05, 0.05)]
    cord = rod("Cord", CLEAR)
    second = rod("Second", AWAY)
    loop = rod("Loop", LOOP)

    wire_data = bpy.data.curves.new("Wire", "CURVE")
    wire_data.dimensions = "3D"
    spline = wire_data.splines.new("POLY")
    spline.points.add(1)
    wire = bpy.data.objects.new("Wire", wire_data)
    scene.collection.objects.link(wire)

    def wire_at(points):
        for point, co in zip(wire.data.splines[0].points, points):
            point.co = (*co, 1.0)
        wire.data.update_tag()
        bpy.context.view_layer.update()

    hair_data = bpy.data.hair_curves.new("Strand")
    hair_data.add_curves([2])
    strand = bpy.data.objects.new("Strand", hair_data)
    scene.collection.objects.link(strand)

    def strand_at(points):
        for point, co in zip(strand.data.points, points):
            point.position = co
        strand.data.update_tag()
        bpy.context.view_layer.update()

    wire_at(upright(0.0, top=2.0, bottom=1.9))
    wire_clear = upright(-2.0)
    strand_clear = upright(-2.5)
    wire_at(wire_clear)
    strand_at(strand_clear)

    dh.save_blend(PROBE_DIR, "start_rod.blend")
    root = dh.configure_state(project_name=PROJECT_NAME, frame_count=4)
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_group_slot_index"])
    addon_root = dh.groups.get_addon_data(scene)

    def make(name, kind, *names, offset=0.0):
        group = dh.api.solver.create_group(name, kind)
        for obj_name in names:
            group.add(obj_name)
        rna = getattr(addon_root, "object_group_%d" % groups_mod.get_group_slot_index(scene, group.uuid))
        rna.use_group_bounding_box_diagonal = False
        rna.contact_gap = 0.0005
        rna.contact_offset = offset
        return group, rna

    _, cloth = make("Cloth", "SHELL", "Sheet")
    cloth.enable_strain_limit = False
    cords, rods = make("Cords", "ROD", "Cord", "Second", "Loop", "Wire", "Strand", offset=0.0022)
    make("Still", "STATIC", "Figure")
    make("Rigid", "PDRD", "Body")

    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    check = dh.api.solver.check_start_pose
    start_check = __import__(pkg + ".core.start_check", fromlist=["summary"])
    start_marks = __import__(pkg + ".core.start_marks", fromlist=["result"])

    def ask(label):
        report = check()
        built, text = try_build(label)
        if built:
            dh.run_and_wait()
        return {"report": report, "built": built, "error": text[-400:]}

    def refused(got, needle, crossing=(), close=()):
        rep = got["report"]
        return (pairs(rep["crossing"]) == sorted(sorted(p) for p in crossing)
                and pairs(rep["too_close"]) == sorted(sorted(p) for p in close)
                and not rep["not_checked"] and not rep["clean"]
                and not got["built"] and needle in got["error"])

    def passes(got):
        return got["report"]["clean"] and got["built"]

    got = ask("clear")
    dh.record("A_clear", passes(got), got)

    place(cord, [(0.3, 0.3, 0.05), (0.3, 0.3, -0.05)])
    got = ask("through")
    dh.record("B_through_cloth", refused(got, "self-intersection", crossing=[("Cord", "Sheet")]), got)

    place(cord, upright(0.0015))
    mesh_near = ask("near-mesh")
    place(cord, CLEAR)
    wire_at(upright(0.0015))
    curve_near = ask("near-curve")
    wire_at(wire_clear)
    strand_at(upright(0.0015))
    hair_near = ask("near-hair")
    strand_at(strand_clear)
    dh.record("C_near_hole",
              refused(mesh_near, "too close", close=[("Cord", "Sheet")])
              and refused(curve_near, "too close", close=[("Sheet", "Wire")])
              and refused(hair_near, "too close", close=[("Sheet", "Strand")]),
              {"mesh": mesh_near, "curve": curve_near, "hair": hair_near})

    place(cord, [(0.3, 0.3, 0.0015), (0.3, 0.3, 0.1)])
    got = ask("near-end")
    dh.record("D_near_end", refused(got, "within contact offset", close=[("Cord", "Sheet")]), got)
    place(cord, CLEAR)

    place(second, [(0.03, 0.02, 0.02), (0.03, 0.1, 0.02), (0.03, 0.2, 0.02)])
    place(cord, [(0.0, 0.06, 0.023), (0.06, 0.06, 0.023)])
    two = ask("rod-rod")
    place(cord, CLEAR)
    place(second, AWAY)
    place(loop, LOOP[:3] + [(3.05, 0.05, 0.003), (3.05, -0.05, 0.003)])
    own = ask("rod-self")
    place(loop, LOOP)
    dh.record("E_rod_rod",
              refused(two, "too close", close=[("Cord", "Second")])
              and refused(own, "too close", close=[("Loop", "Loop")]),
              {"two": two, "self": own})

    place(cord, [(0.05, 0.05, -0.75), (0.05, 0.05, -0.85)])
    through = ask("static-through")
    place(cord, [(0.0, 0.0, -0.7985), (0.1, 0.0, -0.7985)])
    near = ask("static-near")
    dh.record("F_static",
              refused(through, "self-intersection", crossing=[("Cord", "Figure")]) and passes(near),
              {"through": through, "near": near})

    place(cord, [(0.0, 0.0, 0.8985), (0.05, 0.0, 0.8985)])
    got = ask("rigid")
    dh.record("G_rigid", refused(got, "", close=[("Body", "Cord")]), got)
    place(cord, CLEAR)

    place(second, [(2.0, 0.0, 0.0), (2.0015, 0.0, 0.0), (2.2, 0.0, 0.0)])
    got = ask("short")
    dh.record("H_short_segment",
              refused(got, "exceeds rod edge length", close=[("Second", "Second")]), got)
    place(second, AWAY)

    # Wholly pinned through the Static object, and an end held through the sheet.
    place(second, [(0.05, 0.05, -0.75), (0.05, 0.05, -0.8), (0.05, 0.05, -0.85)])
    second.vertex_groups.new(name="All").add([0, 1, 2], 1.0, "REPLACE")
    cords.create_pin("Second", "All")
    place(cord, [(0.3, 0.3, 0.05), (0.3, 0.3, -0.05)])
    cord.vertex_groups.new(name="Both").add([0, 1], 1.0, "REPLACE")
    cords.create_pin("Cord", "Both")
    pinned_only = check()
    rods.pin_vertex_groups[1].allow_intersection = True
    allowed = ask("allowed")
    dh.record("I_allowed",
              pairs(pinned_only["crossing"]) == [["Cord", "Sheet"]] and passes(allowed),
              {"without": pinned_only, "allowed": allowed})
    while len(rods.pin_vertex_groups):
        rods.pin_vertex_groups.remove(0)
    place(second, AWAY)

    place(cord, upright(0.0015))
    cloth.allow_rest_proximity = True
    cloth.rest_proximity_distance = 0.0001
    got = ask("rest-proximity")
    dh.record("J_rest_proximity", passes(got), got)
    cloth.allow_rest_proximity = False
    place(cord, CLEAR)

    wire_at(upright(0.0015))
    check()
    found = start_marks.result(scene, 10**6)
    corners = [len(row) for record in start_marks.records() for row in record["tris"]]
    kept = start_marks.result(scene, 10**6 + 1)
    wire_at(wire_clear)
    gone = start_marks.result(scene, 10**6 + 2)
    dh.record("K_marks",
              bool(found) and found["too_close"] > 0 and found["not_checked"] == 0
              and 2 in corners and 3 in corners and kept == found and gone is None,
              {"found": found, "corners": corners, "kept": kept, "gone": gone})

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
        .replace("<<PROJECT_NAME>>", ctx.project_name)
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 900.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
