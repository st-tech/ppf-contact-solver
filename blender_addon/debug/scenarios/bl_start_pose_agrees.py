# File: scenarios/bl_start_pose_agrees.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# check_start_pose held to the build's own answer: for each scene the check is
# asked, then the scene is built on the server.
#
#   A. clean: nothing reported, and the scene builds.
#   B. allowed_crossing: a crossing under Allow Existing Intersections is not
#      reported, and builds.
#   C. crossing: reported, and the build refuses a self-intersection.
#   D. too_close: sheets inside their Contact Offsets are reported, and the
#      build refuses. S. near_a_static: the same gap over a sheet held at every
#      vertex, which is a collision mesh, is neither reported nor refused.
#   G. closed_seam: two sheets snapped and stitched are clean and build.
#   H. rest_proximity: close sheets Allow Rest Proximity links are clean.
#   I. marks: the viewport marks follow the last check and go when it is stale.
#   J, K. mark positions: the marks lie on the faulty triangles as Blender shows them.
#   L. result: the last check's counts, until a checked object changes.\n#   M. off_pattern: edges far from the flat pattern, with no Strain Limit.
#   E. over_strain: a flat pattern stretched past the Strain Limit is reported,
#      and the encode refuses it.
#   F. the check changes nothing: the current frame and the meshes are as they
#      were, and the panel's button runs.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True
BACKENDS = ("real",)
NOT_PARALLELIZABLE = True


_DRIVER_BODY = r"""
import math
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT_NAME = "<<PROJECT_NAME>>"


def grid(name, size, z, tilt=0.0):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6, size=size,
                                    location=(0.0, 0.0, z))
    obj = bpy.context.object
    obj.name = name
    obj.rotation_euler = (math.radians(tilt), 0.0, 0.0)
    bpy.context.view_layer.update()
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
    return obj


def try_build(label):
    try:
        data_bytes, param_bytes = dh.encode_payload()
        dh.build_and_wait(data_bytes, param_bytes, message="start-pose:" + label, timeout=240.0)
    except (RuntimeError, ValueError) as error:
        return False, str(error)
    return True, ""


try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 6

    lower = grid("Lower", 1.0, 0.0)
    lower.vertex_groups.new(name="All").add(list(range(len(lower.data.vertices))), 1.0, "REPLACE")
    upper = grid("Upper", 0.5, 0.1)

    dh.save_blend(PROBE_DIR, "start_pose.blend")
    root = dh.configure_state(project_name=PROJECT_NAME, frame_count=6)
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_group_slot_index"])
    addon_root = dh.groups.get_addon_data(scene)

    def make(name, obj_name):
        group = dh.api.solver.create_group(name, "SHELL")
        group.add(obj_name)
        rna = getattr(addon_root, "object_group_%d" % groups_mod.get_group_slot_index(scene, group.uuid))
        rna.use_group_bounding_box_diagonal = False
        rna.contact_gap = 0.002
        rna.contact_offset = 0.005
        rna.enable_strain_limit = False
        return group, rna

    held, held_rna = make("Held", "Lower")
    held.create_pin("Lower", "All")
    cloth, rna = make("Cloth", "Upper")

    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)

    def check():
        return dh.api.solver.check_start_pose()

    def meshes():
        return [tuple(round(c, 6) for v in o.data.vertices for c in v.co) for o in (lower, upper)]

    def place(z, tilt):
        for v, co in zip(upper.data.vertices, flat):
            x, y = co
            v.co = (x, y * math.cos(math.radians(tilt)), y * math.sin(math.radians(tilt)))
        upper.location.z = z
        bpy.context.view_layer.update()

    flat = [(v.co.x, v.co.y) for v in upper.data.vertices]

    # Off the start frame the check refuses, and steps nothing.
    scene.frame_set(3)
    before = meshes()
    refused = {}
    for name, call in (("api", check), ("button", bpy.ops.solver.check_start_pose)):
        try:
            call()
        except (RuntimeError, ValueError) as error:
            refused[name] = str(error)
    stayed = scene.frame_current == 3 and meshes() == before
    scene.frame_set(1)
    before = meshes()
    report = check()
    pressed = bpy.ops.solver.check_start_pose()
    dh.record("F_changes_nothing",
              stayed and all("Go to frame 1" in refused.get(n, "") for n in ("api", "button"))
              and scene.frame_current == 1 and meshes() == before and "FINISHED" in pressed,
              {"refused": refused, "stayed": stayed, "pressed": list(pressed)})
    ok, text = try_build("clean")
    dh.record("A_clean", report["clean"] and ok, {"report": report, "built": ok, "error": text[-400:]})

    place(0.013, 30.0)
    rna.allow_existing_intersection = True
    report = check()
    ok, text = try_build("allowed")
    dh.record("B_allowed_crossing", report["clean"] and ok,
              {"report": report, "built": ok, "error": text[-400:]})
    rna.allow_existing_intersection = False

    report = check()
    ok, text = try_build("crossing")
    dh.record("C_crossing",
              len(report["crossing"]) == 1 and report["crossing"][0]["count"] > 0
              and {report["crossing"][0]["a"], report["crossing"][0]["b"]} == {"Lower", "Upper"}
              and not ok and "self-intersection" in text,
              {"report": report, "built": ok, "error": text[-400:]})

    place(0.006, 0.0)
    report = check()
    ok, text = try_build("static")
    dh.record("S_near_a_static", report["clean"] and ok,
              {"report": report, "built": ok, "error": text[-400:]})

    lower.vertex_groups["All"].remove([0])
    report = check()
    ok, text = try_build("close")
    dh.record("D_too_close",
              not report["crossing"] and len(report["too_close"]) == 1
              and abs(report["too_close"][0]["required"] - 0.01) < 1e-6
              and abs(report["too_close"][0]["closest"] - 0.006) < 1e-4
              and not ok and "too close" in text,
              {"report": report, "built": ok, "error": text[-400:]})

    place(0.1, 0.0)
    assigned = rna.assigned_objects[0]
    assigned.rest_shape_source = "UV_PATTERN"
    # The grid's UVs span 0..1 over its 0.5 m side; 0.42 m per unit starts it 19% over.
    assigned.pattern_scale = 0.42
    rna.enable_strain_limit = True
    rna.strain_limit_percent = 5.0
    report = check()
    ok, text = try_build("strain")
    row = report["over_strain"][0] if report["over_strain"] else {}
    dh.record("E_over_strain",
              row.get("object") == "Upper" and row.get("count", 0) > 0
              and abs(row.get("worst_percent", 0.0) - 19.05) < 0.1
              and not ok and "Strain Limit" in text,
              {"report": report, "built": ok, "error": text[-400:]})

    # G. closed seam: Snap brings two sheets together and stitches them, inside
    # their Contact Offsets, and both the check and the build take it.
    rna.enable_strain_limit = False
    assigned.rest_shape_source = "INITIAL"
    place(0.0, 0.0)
    upper.location.x = 0.8
    bpy.context.view_layer.update()
    dh.api.solver.snap("Upper", "Lower")
    bpy.context.view_layer.update()
    report = check()
    ok, text = try_build("seam")
    dh.record("G_closed_seam", report["clean"] and ok,
              {"report": report, "built": ok, "error": text[-400:],
               "gap": upper.location.x - 0.75})

    # H. rest_proximity: sheets inside their Contact Offsets that Allow Rest
    # Proximity links are neither reported nor refused.
    dh.api.solver.remove_merge_pair("Upper", "Lower")
    lower.vertex_groups["All"].remove([0])
    place(0.006, 0.0)
    upper.location.x = 0.0
    bpy.context.view_layer.update()
    for side in (held_rna, rna):
        side.allow_rest_proximity = True
        side.rest_proximity_distance = 0.02
    report = check()
    ok, text = try_build("proximity")
    dh.record("H_rest_proximity", report["clean"] and ok,
              {"report": report, "built": ok, "error": text[-400:]})

    # I. marks: what the check faults is drawn on the start frame, and dropped
    # by an edit, a move, a clean check and fetched frames.
    marks = __import__(pkg + ".core.start_marks", fromlist=["marked"])
    overlay = __import__(pkg + ".ui.dynamics.overlay", fromlist=["_object_update_epoch"])

    def drawn():
        bpy.context.view_layer.update()
        return [r["type"] for r in marks.marked(scene, overlay._object_update_epoch[0])]

    for side in (held_rna, rna):
        side.allow_rest_proximity = False
    scene.frame_set(1)
    place(0.006, 0.0)
    report = check()
    seen = {"close": drawn()}
    seen["triangles"] = [len(r["tris"]) for r in marks.records()]
    scene.frame_set(3)
    seen["other_frame"] = drawn()
    scene.frame_set(1)
    seen["back"] = drawn()
    upper.data.vertices[0].co.z += 0.001
    upper.data.update()
    seen["edited"] = drawn()
    check()
    upper.location.x += 0.001
    seen["moved"] = drawn()
    place(0.01, 40.0)
    check()
    seen["crossing"] = drawn()
    place(0.1, 0.0)
    check()
    seen["clean"] = drawn()
    ok, text = try_build("marks")
    dh.run_and_wait()
    place(0.006, 0.0)
    check()
    seen["before_fetch"] = drawn()
    dh.fetch_and_drain()
    seen["fetched"] = marks.frame()
    dh.record("I_marks",
              seen["close"] == ["start_too_close"] and seen["back"] == seen["close"]
              and all(n > 0 for n in seen["triangles"])
              and seen["other_frame"] == [] and seen["edited"] == [] and seen["moved"] == []
              and "start_crossing" in seen["crossing"] and seen["clean"] == []
              and seen["before_fetch"] == ["start_too_close"] and seen["fetched"] is None,
              {"seen": seen, "built": ok, "error": text[-400:]})

    # J. mark_positions: every marked triangle is one of the meshes' own, where
    # Blender shows it, and the crossing marks straddle the other sheet, with a
    # moved, turned and scaled object and a scaled world.
    root.state.world_scaling = 2.0
    scene.frame_set(1)
    place(0.0, 0.0)
    upper.rotation_euler = (math.radians(50.0), 0.0, math.radians(30.0))
    upper.location = (0.2, -0.15, 0.02)
    upper.scale = (1.2, 0.8, 1.0)
    bpy.context.view_layer.update()

    def shown(obj):
        obj.data.calc_loop_triangles()
        return [[tuple(obj.matrix_world @ obj.data.vertices[i].co) for i in tri.vertices]
                for tri in obj.data.loop_triangles]

    real = shown(lower) + shown(upper)

    def is_real(tri):
        return any(max(abs(a - b) for p, q in zip(tri, r) for a, b in zip(p, q)) < 1e-5
                   for r in real)

    report = check()
    positions = {}
    for record in marks.records():
        row = {"count": len(record["tris"]), "stray": sum(not is_real(t) for t in record["tris"])}
        if record["type"] == "start_crossing":
            # The lower sheet is the plane z = 0, under the whole upper one.
            row["off_the_crossing"] = sum(
                not (min(p[2] for p in t) <= 1e-5 and max(p[2] for p in t) >= -1e-5)
                for t in record["tris"])
        positions[record["type"]] = row
    dh.record("J_mark_positions",
              "start_crossing" in positions and "start_too_close" in positions
              and all(r["count"] and not r["stray"] and not r.get("off_the_crossing")
                      for r in positions.values()),
              {"positions": positions, "report": report})

    assigned.rest_shape_source = "UV_PATTERN"
    assigned.pattern_scale = 0.32
    rna.enable_strain_limit = True
    upper.location.z = 0.4
    bpy.context.view_layer.update()
    real = shown(lower) + shown(upper)
    check()
    strain = {r["type"]: {"count": len(r["tris"]), "stray": sum(not is_real(t) for t in r["tris"])}
              for r in marks.records()}
    dh.record("K_strain_mark_positions",
              list(strain) == ["start_over_strain"] and strain["start_over_strain"]["count"] > 0
              and not strain["start_over_strain"]["stray"],
              {"strain": strain})

    # L. result: what a panel asks at every redraw.
    rna.enable_strain_limit = False
    assigned.rest_shape_source = "INITIAL"
    root.state.world_scaling = 1.0
    upper.rotation_euler = (0.0, 0.0, 0.0)
    upper.scale = (1.0, 1.0, 1.0)
    upper.location = (0.0, 0.0, 0.4)
    bpy.context.view_layer.update()

    def result_now(of=None):
        bpy.context.view_layer.update()
        return marks.result(of or scene, overlay.object_update_epoch())

    marks.clear()
    got = {"unchecked": result_now()}
    check()
    got["clean"] = result_now()
    got["other_scene"] = result_now(bpy.data.scenes.new("Other"))
    scene.frame_set(3)
    got["off_frame"] = result_now()
    scene.frame_set(1)
    upper.location.x += 0.001
    got["moved"] = result_now()
    upper.location = (0.0, 0.0, 0.006)
    bpy.context.view_layer.update()
    check()
    got["close"] = result_now()
    zeros = {"crossing": 0, "too_close": 0, "off_pattern": 0, "over_strain": 0, "squeezed": 0,
             "refused": 0, "blocked": 0, "in_the_way": 0, "not_checked": 0}
    dh.record("L_result",
              got["unchecked"] is None and got["clean"] == zeros
              and got["other_scene"] is None and got["off_frame"] == zeros
              and got["moved"] is None and got["close"] is not None
              and got["close"]["too_close"] > 0 and got["close"]["crossing"] == 0,
              {"got": got})

    # M. off_pattern: an edge far from its pattern length is refused with the
    # Strain Limit off, too.
    upper.location = (0.0, 0.0, 0.4)
    assigned.rest_shape_source = "UV_PATTERN"
    rna.enable_strain_limit = False
    seen = {}
    for label, pattern_scale in (("tenth", 10.0), ("cut", 0.5)):
        assigned.pattern_scale = pattern_scale
        bpy.context.view_layer.update()
        report = check()
        ok, text = try_build("pattern_" + label)
        seen[label] = {"report": report, "built": ok, "error": text[-300:],
                       "marks": [r["type"] for r in marks.records()]}
    far, cut = seen["tenth"], seen["cut"]
    dh.record("M_off_pattern",
              not far["built"] and "far from its flat pattern" in far["error"]
              and [r["count"] for r in far["report"]["off_pattern"]] == [72]
              and far["report"]["over_strain"] == [] and far["marks"] == ["start_off_pattern"]
              and cut["built"] and cut["report"]["clean"],
              seen)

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
        .replace("<<PROJECT_NAME>>", ctx.project_name)
        .replace("<<PROJECT_ROOT>>", ctx.project_root.replace("\\", "/"))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 900.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
