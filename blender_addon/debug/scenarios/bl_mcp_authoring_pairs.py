# File: scenarios/bl_mcp_authoring_pairs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Authoring calls that must not report success, or destroy anything, when they
# cannot do what was asked. Every assertion reads Blender's own data.
#
# Assertions:
#   A. ``a_spin_is_not_pasted_where_none_is_solved`` -- pasting keyframes that
#      spin onto a ROD or SAND object is refused (MCP and the panel button),
#      writing nothing, while a translation-only clipboard pastes onto both
#      and the spinning one onto a SHELL object.
#   B. ``a_pair_no_snap_can_stitch_is_refused`` -- add_merge_pair and the
#      Python API refuse a PDRD, a SAND and a STATIC-STATIC pair; a SHELL pair
#      and an ungrouped object are taken.
#   C. ``a_type_change_makes_a_snapped_pair_a_problem`` -- a snapped SHELL
#      pair whose group becomes PDRD reports a problem and the encoder refuses
#      it, and is whole again as SHELL.
#   D. ``no_grain_leaves_the_mesh`` -- a radius no grain fits is refused by
#      the panel button and the tool with the faces still there.
#   E. ``a_small_radius_builds_only_the_cells_it_keeps`` -- the seeding of a
#      radius far below the box allocates for the cap, not for the box.
#   F. ``an_example_integer_stays_in_the_panel_field`` -- populate_example
#      refuses an integer past 32 bits and adds no scene.
#   G. ``a_refused_add_marks_no_object`` -- add_objects_to_group refusing a
#      camera writes it no identity property.
#   H. ``a_refused_button_keeps_the_selected_row`` -- select_pin_vertices out
#      of Edit Mode and a capture that does not start leave the pin and object
#      lists on the rows they showed.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# Drives the add-on's in-process MCP server and never asks the solver to step.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS runners block loopback HTTP to Blender's in-process MCP server, so the
# rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import tracemalloc

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [2900]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


def ok(reply):
    return reply.get("status") == "success"


def refused(reply):
    return reply.get("status") == "error"


try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    def cube(name, x):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, 0, 0))
        obj = bpy.context.object
        obj.name = name
        return obj

    for i, name in enumerate(("Cloth", "Patch", "Rod", "Grains", "Rigid",
                              "WallA", "WallB", "Loose", "Solid")):
        cube(name, 3 * i)
    camera = bpy.data.objects.new("Eye", bpy.data.cameras.new("Eye"))
    bpy.context.scene.collection.objects.link(camera)

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    scene = bpy.context.scene
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_active_group_by_uuid"])
    api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver

    def rna(uuid):
        return groups_mod.get_active_group_by_uuid(scene, uuid)

    def make(kind, *objects):
        uuid = call("create_group", {"type": kind})["group_uuid"]
        if objects:
            call("add_objects_to_group",
                 {"group_uuid": uuid, "object_names": list(objects)})
        return uuid

    converted = call("convert_to_particle_mesh",
                     {"object_name": "Grains", "grain_radius": 0.1})
    shell = make("SHELL", "Cloth", "Patch")
    rod = make("ROD", "Rod")
    sand = make("SAND", "Grains")
    rigid = make("PDRD", "Rigid")
    static = make("STATIC", "WallA", "WallB")

    # ----- A --------------------------------------------------------
    def at(uuid, name):
        return {"group_uuid": uuid, "object_name": name}

    def frames(uuid, name):
        return [k["frame"] for k in
                call("list_velocity_keyframes", at(uuid, name))["keyframes"]]

    call("add_velocity_keyframe", dict(at(shell, "Cloth"), frame=3,
                                       direction=[1, 0, 0], speed=1.0,
                                       angular_speed=90.0))
    call("add_velocity_keyframe", dict(at(rod, "Rod"), frame=7,
                                       direction=[0, 0, 1], speed=1.0))
    call("copy_velocity_keyframes", at(shell, "Cloth"))
    spin = {
        "rod": call("paste_velocity_keyframes", at(rod, "Rod")),
        "sand": call("paste_velocity_keyframes", at(sand, "Grains")),
    }
    kept = [frames(rod, "Rod"), frames(sand, "Grains")]
    # The panel button, on the same clipboard and object.
    group = rna(rod)
    group.velocity_object_selection = group.assigned_objects[0].uuid
    slot = groups_mod.get_group_slot_index(scene, rod)
    try:
        bpy.ops.object.paste_velocity_keyframes(group_index=slot)
        panel = "pasted"
    except RuntimeError as exc:
        panel = str(exc)
    onto_shell = call("paste_velocity_keyframes", at(shell, "Patch"))
    call("copy_velocity_keyframes", at(rod, "Rod"))
    straight = {
        "rod": call("paste_velocity_keyframes", at(rod, "Rod")),
        "sand": call("paste_velocity_keyframes", at(sand, "Grains")),
    }
    mcp_check(result, "A_a_spin_is_not_pasted_where_none_is_solved",
              all(refused(v) for v in spin.values()) and kept == [[7], []]
              and "angular velocity" in panel and ok(onto_shell)
              and frames(shell, "Patch") == [3]
              and all(ok(v) for v in straight.values())
              and frames(sand, "Grains") == [7],
              {"spin": spin, "kept": kept, "panel": panel,
               "shell": onto_shell, "straight": straight})

    # ----- B --------------------------------------------------------
    def pair(a, b):
        return call("add_merge_pair", {"object_a": a, "object_b": b})

    bad = {
        "pdrd": pair("Cloth", "Rigid"),
        "sand": pair("Cloth", "Grains"),
        "static": pair("WallA", "WallB"),
    }
    try:
        api.add_merge_pair("Cloth", "Rigid")
        scripted = "added"
    except ValueError as exc:
        scripted = str(exc)
    listed_bad = call("list_merge_pairs")["pairs"]
    good = {"shell": pair("Cloth", "Patch"), "ungrouped": pair("Cloth", "Loose")}
    mcp_check(result, "B_a_pair_no_snap_can_stitch_is_refused",
              all(refused(v) for v in bad.values())
              and "cannot be stitched" in scripted and listed_bad == []
              and all(ok(v) and v.get("added") for v in good.values()),
              {"bad": bad, "scripted": scripted, "listed": listed_bad,
               "good": good})
    call("clear_merge_pairs")

    # ----- C --------------------------------------------------------
    solid = make("SOLID", "Solid")
    lone = make("SHELL", "Loose")
    snapped = call("snap_to_vertices", {"object_a": "Loose", "object_b": "Solid"})
    before = call("list_merge_pairs")["pairs"]
    call("set_group_type", {"group_uuid": lone, "type": "PDRD"})
    after = call("list_merge_pairs")["pairs"]
    params = __import__(pkg + ".core.encoder.params",
                        fromlist=["_encode_cross_stitch"])
    try:
        params._encode_cross_stitch(bpy.context)
        encoded = "shipped"
    except ValueError as exc:
        encoded = str(exc)
    call("set_group_type", {"group_uuid": lone, "type": "SHELL"})
    again = call("list_merge_pairs")["pairs"]
    mcp_check(result, "C_a_type_change_makes_a_snapped_pair_a_problem",
              ok(snapped) and before[0]["problem"] is None
              and "cannot be stitched" in (after[0]["problem"] or "")
              and "cannot be stitched" in encoded
              and again[0]["problem"] is None,
              {"snapped": snapped, "before": before, "after": after,
               "encoded": encoded, "again": again})

    # ----- D --------------------------------------------------------
    stone = cube("Stone", 40)
    mesh_name = stone.data.name
    try:
        bpy.ops.ppf.convert_to_particle_mesh("EXEC_DEFAULT", grain_radius=5.0)
        button = "converted"
    except RuntimeError as exc:
        button = str(exc)
    tool = call("convert_to_particle_mesh",
                {"object_name": "Stone", "grain_radius": 5.0})
    left = [stone.data.name, len(stone.data.polygons),
            len(stone.modifiers), stone.get("particle_mesh")]
    mcp_check(result, "D_no_grain_leaves_the_mesh",
              "No grains fit" in button and refused(tool)
              and left == [mesh_name, 6, 0, None] and ok(converted),
              {"button": button, "tool": tool, "left": left})

    # ----- E --------------------------------------------------------
    sand_ops = __import__(pkg + ".ui.dynamics.sand_ops",
                          fromlist=["seed_inside_eroded"])
    cap = sand_ops.MAX_CANDIDATES
    sand_ops.MAX_CANDIDATES = 2000
    block = cube("Block", 50)
    bpy.context.view_layer.update()
    tracemalloc.start()
    try:
        # About 1.7e6 cells over a unit box, of which 2000 are kept.
        cloud, stats = sand_ops.seed_inside_eroded(block, 0.01, 0.0)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
        sand_ops.MAX_CANDIDATES = cap
    mcp_check(result, "E_a_small_radius_builds_only_the_cells_it_keeps",
              stats["candidates"] == 2000 and len(cloud) > 0
              and peak < 20 * 1024 * 1024,
              {"peak": peak, "stats": stats})

    # ----- F --------------------------------------------------------
    examples = call("list_examples")["examples"]
    found = [(e["key"], p["name"]) for e in examples if not e["error"]
             for p in e["parameters"] if p["kind"] == "INT"]
    scenes = len(bpy.data.scenes)
    huge = call("populate_example",
                {"example": found[0][0], "parameters": {found[0][1]: -(2 ** 40)}})
    mcp_check(result, "F_an_example_integer_stays_in_the_panel_field",
              refused(huge) and "32-bit" in huge.get("message", "")
              and len(bpy.data.scenes) == scenes,
              {"asked": found[0], "reply": huge})

    # ----- G --------------------------------------------------------
    added = call("add_objects_to_group",
                 {"group_uuid": shell, "object_names": ["Eye"]})
    marks = sorted(camera.keys())
    mcp_check(result, "G_a_refused_add_marks_no_object",
              refused(added) and marks == [], {"reply": added, "marks": marks})

    # ----- H --------------------------------------------------------
    cloth = bpy.data.objects["Cloth"]
    for name in ("one", "two"):
        cloth.vertex_groups.new(name=name).add([0, 1], 1.0, "REPLACE")
        call("add_pin_vertex_group",
             {"group_uuid": shell, "vertex_group_identifier": "Cloth::" + name})
    rna(shell).pin_vertex_groups_index = 1
    select = call("select_pin_vertices",
                  {"group_uuid": shell, "vertex_group_identifier": "Cloth::one"})
    pin_row = rna(shell).pin_vertex_groups_index
    # A deforming collider whose mesh has no vertex, so the capture cancels.
    hollow = bpy.data.objects.new("Hollow", bpy.data.meshes.new("Hollow"))
    scene.collection.objects.link(hollow)
    hollow.modifiers.new("bend", "ARMATURE")
    added = call("add_objects_to_group",
                 {"group_uuid": static, "object_names": ["Hollow"]})
    rna(static).assigned_objects_index = 0
    capture = call("capture_static_deformation",
                   {"group_uuid": static, "object_name": "Hollow"})
    object_row = rna(static).assigned_objects_index
    mcp_check(result, "H_a_refused_button_keeps_the_selected_row",
              refused(select) and pin_row == 1 and ok(added)
              and "did not start" in capture.get("message", "")
              and object_row == 0,
              {"select": select, "pin_row": pin_row, "added": added,
               "capture": capture, "object_row": object_row})

    call("clear_solver")
    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
