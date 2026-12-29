# File: scenarios/bl_start_pose_rigid.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# check_start_pose on rigid (PDRD) bodies, held to the build's own answer: for
# each scene the check is asked, then the scene is built on the server.
#
#   A. clear: a box above a sheet is clean, builds and runs.
#   B. through_cloth: a box crossing the sheet is reported and refused.
#   C. near_cloth: a box inside the two Contact Offsets of the sheet.
#   D. body_in_body: two rigid bodies crossing each other.
#   E. through_figure: a box crossing a Static object.
#   F. own_triangles: two parts of one body crossing is no crossing without a
#      Contact Offset, and builds and runs; with one the build refuses it, and
#      the check reports it too close.
#   G. not_checked: with an invisible wall the answer is not clean, and the
#      summary names what was left out.
#   H. shared_corner: two triangles of one mesh sharing a corner, the edge
#      facing it through the other, are reported and refused; overlapping in
#      their plane instead, they are neither.
#   I. allowed_edges: two sheets crossing only along edges that allowing pins
#      hold are not reported, build and run, though neither triangle is wholly
#      held; inside Contact Offsets the build refuses them as too close.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True
BACKENDS = ("real",)
NOT_PARALLELIZABLE = True


_DRIVER_BODY = r"""
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT_NAME = "<<PROJECT_NAME>>"


def box(name, z, size=0.2, at=(0.0, 0.0)):
    bpy.ops.mesh.primitive_cube_add(size=size, location=(at[0], at[1], z))
    obj = bpy.context.object
    obj.name = name
    return obj


def try_build(label):
    try:
        data_bytes, param_bytes = dh.encode_payload()
        dh.build_and_wait(data_bytes, param_bytes, message="start-rigid:" + label, timeout=240.0)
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
    first = box("First", 0.3)
    second = box("Second", 0.8)
    floor = box("Figure", -1.0, size=0.4)
    # One body of two boxes, one crossing the other.
    part = box("Part", 0.0, at=(2.0, 0.0))
    other = box("Twin", 0.07, at=(2.07, 0.07))
    bpy.ops.object.select_all(action="DESELECT")
    part.select_set(True)
    other.select_set(True)
    bpy.context.view_layer.objects.active = part
    bpy.ops.object.join()
    twin = part
    twin.name = "Twin"
    bpy.context.view_layer.update()

    dh.save_blend(PROBE_DIR, "start_rigid.blend")
    root = dh.configure_state(project_name=PROJECT_NAME, frame_count=4)
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_group_slot_index"])
    addon_root = dh.groups.get_addon_data(scene)

    def make(name, kind, *names):
        group = dh.api.solver.create_group(name, kind)
        for obj_name in names:
            group.add(obj_name)
        rna = getattr(addon_root, "object_group_%d" % groups_mod.get_group_slot_index(scene, group.uuid))
        rna.use_group_bounding_box_diagonal = False
        rna.contact_gap = 0.002
        rna.contact_offset = 0.005
        return rna

    cloth = make("Cloth", "SHELL", "Sheet")
    cloth.enable_strain_limit = False
    rigid = make("Rigid", "PDRD", "First", "Second")
    joined = make("Joined", "PDRD", "Twin")
    make("Still", "STATIC", "Figure")
    rigid.contact_offset = 0.005
    joined.contact_offset = 0.0

    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    check = dh.api.solver.check_start_pose
    start_check = __import__(pkg + ".core.start_check", fromlist=["summary"])

    def move(obj, z, x=0.0):
        obj.location = (x, 0.0, z)
        bpy.context.view_layer.update()

    def case(name, label, ok_report, built_expected, needle=""):
        report = check()
        built, text = try_build(label)
        passed = ok_report(report) and built == built_expected and needle in text
        dh.record(name, passed, {"report": report, "built": built, "error": text[-400:]})
        return report

    case("A_clear", "clear", lambda rep: rep["clean"] and not rep["not_checked"], True)
    dh.run_and_wait()

    move(first, 0.04)
    case("B_through_cloth", "through",
         lambda rep: pairs(rep["crossing"]) == [["First", "Sheet"]] and not rep["clean"],
         False, "self-intersection")

    # A 0.2 box at z 0.106 leaves 6 mm under its bottom face: inside 5 + 5 mm.
    move(first, 0.106)
    case("C_near_cloth", "near",
         lambda rep: pairs(rep["too_close"]) == [["First", "Sheet"]] and not rep["crossing"],
         False, "too close")

    move(first, 0.3)
    move(second, 0.38, 0.07)
    case("D_body_in_body", "bodies",
         lambda rep: pairs(rep["crossing"]) == [["First", "Second"]],
         False, "self-intersection")

    move(second, 0.8)
    move(first, -0.75)
    case("E_through_figure", "figure",
         lambda rep: pairs(rep["crossing"]) == [["Figure", "First"]],
         False, "self-intersection")

    move(first, 0.3)
    own = case("F_own_triangles", "own-plain", lambda rep: rep["clean"], True)
    dh.run_and_wait()
    joined.contact_offset = 0.001
    report = check()
    built, text = try_build("own-offset")
    dh.record("F_own_triangles",
              own["clean"] and not report["crossing"]
              and pairs(report["too_close"]) == [["Twin", "Twin"]]
              and not built and "too close" in text,
              {"plain": own, "offset": report, "built": built, "error": text[-400:]})
    joined.contact_offset = 0.0

    mesh = bpy.data.meshes.new("Fold")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0.3, 0.3, -0.2), (0.3, 0.3, 0.2)],
                     [], [(0, 1, 2), (0, 3, 4)])
    fold = bpy.data.objects.new("Fold", mesh)
    scene.collection.objects.link(fold)
    fold.location = (-3.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    folded = make("Folded", "SHELL", "Fold")
    folded.enable_strain_limit = False
    folded.contact_offset = 0.0
    pierced = check()
    built, text = try_build("shared-corner")
    mesh.vertices[3].co = (0.6, 0.2, 0.0)
    mesh.vertices[4].co = (0.2, 0.6, 0.0)
    mesh.update()
    bpy.context.view_layer.update()
    flat = check()
    flat_built, flat_text = try_build("shared-flat")
    dh.record("H_shared_corner",
              pairs(pierced["crossing"]) == [["Fold", "Fold"]]
              and not built and "self-intersection" in text
              and flat["clean"] and flat_built,
              {"pierced": pierced, "built": built, "error": text[-400:],
               "flat": flat, "flat_built": flat_built, "flat_error": flat_text[-400:]})

    def held_triangle(name, corners):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([[0.02 * c for c in corner] for corner in corners], [], [(0, 1, 2)])
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        obj.location = (-5.0, 0.0, 0.0)
        obj.vertex_groups.new(name="Edge").add([0, 1], 1.0, "REPLACE")
        bpy.context.view_layer.update()
        group = make(name + "Group", "SHELL", name)
        group.enable_strain_limit = False
        group.contact_offset = 0.0
        dh.api.solver.get_group(group.uuid).create_pin(name, "Edge")
        group.pin_vertex_groups[0].allow_intersection = True
        return group

    fold.location = (-3.0, 0.0, 3.0)
    # Each one's held edge goes through the other; no free edge does.
    level = held_triangle("Level", [(0, -1, 0), (0, 1, 0), (2, 0, 0)])
    held_triangle("Upright", [(1, 0, -1), (1, 0, 1), (-1, 0, 0)])
    report = check()
    built, text = try_build("allowed-edges")
    if built:
        dh.run_and_wait()
    # Each held edge stays 0.0089 from the other's nearest edge.
    level.contact_offset = 0.012
    offset = check()
    offset_built, offset_text = try_build("allowed-edges-offset")
    dh.record("I_allowed_edges",
              report["clean"] and built
              and pairs(offset["too_close"]) == [["Level", "Upright"]] and not offset["crossing"]
              and not offset_built and "too close" in offset_text,
              {"plain": report, "built": built, "error": text[-400:], "offset": offset,
               "offset_built": offset_built, "set": level.contact_offset, "offset_error": offset_text[-400:]})
    level.contact_offset = 0.0

    scene_state = root.state
    wall = scene_state.invisible_colliders.add()
    wall.collider_type = "WALL"
    wall.position = (0.0, 0.0, -3.0)
    report = check()
    said = start_check.summary(report)
    dh.record("G_not_checked",
              not report["clean"] and report["not_checked_names"] == ["invisible colliders"]
              and "not fully checked: invisible colliders" in said
              and not report["crossing"] and not report["too_close"],
              {"report": report, "said": said})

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
