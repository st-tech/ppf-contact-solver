# File: scenarios/bl_mcp_pin_motion_and_selection.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A pin's motion is its own, and the curve and hair pickers are readable.
#
# A captured pin keeps its motion in a file named after the object and the
# vertex group, which outlives the pin. A pin added again under that name has
# captured nothing, so keyframing it has to ship the keyframes, not the file.
#
# The pin list's Create button pins the Edit Mode selection of a curve or a
# Hair Curves object, and its pulldown offers a hair's point attributes. Both
# are reads a client needs to do the same over MCP.
#
# Assertions:
#   A. ``captured_pin_ships_its_capture`` -- set_pin_animation's frames reach
#      the encoder and the status reports them.
#   B. ``readded_pin_ships_its_keyframes`` -- after remove_pin_vertex_group,
#      the pin added again and keyed ships the keys and reports no cache.
#   C. ``readded_group_pin_ships_its_keyframes`` -- the same after
#      delete_group, with the object assigned to a new group.
#   D. ``reopened_file_ships_the_keyframes`` -- saving and opening the file
#      does not hand the pin the old capture.
#   E. ``curve_selection_is_what_create_pins`` -- get_object_vertices with
#      selected reads the control points Create pins; Object Mode refuses it.
#   F. ``hair_selection_and_weights_are_what_create_pins`` -- the same for
#      Hair Curves, with the weights of a painted selection.
#   G. ``hair_pin_names_are_listed`` -- list_vertex_groups reports a hair's
#      attributes and Roots with their counts; a curve stays refused.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# It drives the add-on's in-process MCP server and encodes a scene without a
# server, and never asks the solver to step.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import json
import os
import tempfile

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    for existing in list(bpy.data.objects):
        bpy.data.objects.remove(existing, do_unlink=True)

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    rid = [0]

    def call(name, arguments=None):
        rid[0] += 1
        payload, _raw = mcp_tool(pkg, url, name, arguments or {}, request_id=rid[0])
        return payload

    def must(name, arguments=None):
        payload = call(name, arguments)
        if payload.get("status") != "success":
            raise RuntimeError("%s(%r): %r" % (name, arguments, payload))
        return payload

    pin_encoder = __import__(pkg + ".core.encoder.pin",
                             fromlist=["_encode_pin_config"])
    models = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])

    def lift():
        # How far the pinned vertex rises along the shipped track.
        scene = bpy.context.scene
        config = pin_encoder._encode_pin_config(
            bpy.context,
            list(models.iterate_active_object_groups(scene)),
            models.get_addon_data(scene).state, 60.0, 1,
        )
        tracks = [t for pins in config.values() for pin in pins.values()
                  for t in pin.get("pin_anim", {}).values()]
        assert len(tracks) == 1, config
        # Solver space is Y-up.
        ys = [float(p[1]) for p in tracks[0]["position"]]
        return round(max(ys) - min(ys), 4)

    bpy.ops.mesh.primitive_plane_add(size=2.0)
    sheet = bpy.context.object
    sheet.name = "Sheet"
    scene = bpy.context.scene
    base = [list(v.co) for v in sheet.data.vertices]
    group = must("create_group", {"name": "Cloth", "type": "SHELL"})["group_uuid"]
    must("add_objects_to_group", {"group_uuid": group, "object_names": ["Sheet"]})
    must("create_vertex_group",
         {"object_name": "Sheet", "name": "Hold", "indices": [0]})

    def pin_args(group_uuid):
        return {"group_uuid": group_uuid, "vertex_group_identifier": "Sheet::Hold"}

    def capture(group_uuid):
        raised = [[c[0], c[1], c[2] + (7.0 if i == 0 else 0.0)]
                  for i, c in enumerate(base)]
        must("set_pin_animation",
             dict(pin_args(group_uuid), positions=[base, raised]))

    def keyframe(group_uuid):
        # Key the pinned vertex one unit up over ten frames.
        for frame, height in ((1, 0.0), (10, 1.0)):
            scene.frame_set(frame)
            sheet.data.vertices[0].co.z = height
            must("add_pin_keyframe", pin_args(group_uuid))
        scene.frame_set(1)

    def status(group_uuid):
        return must("get_pin_deformation_status", pin_args(group_uuid))

    # ----- A --------------------------------------------------------
    must("add_pin_vertex_group", pin_args(group))
    capture(group)
    shipped = lift()
    seen = status(group)
    mcp_check(result, "A_captured_pin_ships_its_capture",
              shipped == 7.0 and seen["has_cache"] and seen["frame_count"] == 2
              and seen["has_captured_anim_flag"],
              {"lift": shipped, "status": seen})

    # ----- B --------------------------------------------------------
    must("remove_pin_vertex_group", pin_args(group))
    must("add_pin_vertex_group", pin_args(group))
    keyframe(group)
    shipped = lift()
    seen = status(group)
    cleared = call("clear_pin_deformation", pin_args(group))
    mcp_check(result, "B_readded_pin_ships_its_keyframes",
              shipped == 1.0 and not seen["has_cache"] and seen["frame_count"] == 0
              and cleared.get("status") == "error",
              {"lift": shipped, "status": seen, "clear": cleared})

    # ----- C --------------------------------------------------------
    must("delete_pin_keyframes", pin_args(group))
    capture(group)
    must("delete_group", {"group_uuid": group})
    sheet.data.vertices[0].co.z = 0.0
    group = must("create_group", {"name": "Again", "type": "SHELL"})["group_uuid"]
    must("add_objects_to_group", {"group_uuid": group, "object_names": ["Sheet"]})
    must("add_pin_vertex_group", pin_args(group))
    keyframe(group)
    shipped = lift()
    mcp_check(result, "C_readded_group_pin_ships_its_keyframes",
              shipped == 1.0 and not status(group)["has_cache"],
              {"lift": shipped})

    # ----- E --------------------------------------------------------
    must("create_curve", {"name": "Strand"})
    must("add_curve_spline",
         {"name": "Strand", "points": [[0, 0, 1], [1, 0, 1], [2, 0, 1]]})
    must("finalize_curve", {"name": "Strand"})
    rod = must("create_group", {"name": "Rods", "type": "ROD"})["group_uuid"]
    must("add_objects_to_group", {"group_uuid": rod, "object_names": ["Strand"]})

    hair_data = bpy.data.hair_curves.new("HairData")
    hair_data.add_curves([5, 5])
    hair_data.attributes["position"].data.foreach_set(
        "vector",
        np.array([(0.1 * i, 3.0, 0.2 * c) for c in range(2) for i in range(5)],
                 dtype=np.float32).ravel())
    hair = bpy.data.objects.new("Hair", hair_data)
    bpy.context.collection.objects.link(hair)
    must("add_objects_to_group", {"group_uuid": rod, "object_names": ["Hair"]})

    slot = models.get_group_slot_index(scene, rod)

    def edit(obj):
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")

    def read_selection(name):
        return must("get_object_vertices", {"object_name": name, "selected": True})

    outside = call("get_object_vertices", {"object_name": "Strand", "selected": True})
    strand = bpy.data.objects["Strand"]
    edit(strand)
    for i, point in enumerate(strand.data.splines[0].bezier_points):
        point.select_control_point = i != 1
    read = read_selection("Strand")
    created = bpy.ops.object.create_pin_vertex_group(
        "EXEC_DEFAULT", group_index=slot, vg_name="ends")
    bpy.ops.object.mode_set(mode="OBJECT")
    stored = json.loads(strand["_pin_ends"])
    indices = [row["index"] for row in read["vertices"]]
    mcp_check(result, "E_curve_selection_is_what_create_pins",
              outside.get("status") == "error" and "FINISHED" in created
              and indices == [0, 2] and stored == indices
              and all("weight" not in row for row in read["vertices"]),
              {"read": read, "stored": stored, "outside": outside})

    # ----- F --------------------------------------------------------
    painted = [0.0, 0.25, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.75]
    edit(hair)
    old = hair.data.attributes.get(".selection")
    if old is not None:
        hair.data.attributes.remove(old)
    selection = hair.data.attributes.new(".selection", "FLOAT", "POINT")
    selection.data.foreach_set("value", np.array(painted, dtype=np.float32))
    read = read_selection("Hair")
    created = bpy.ops.object.create_pin_vertex_group(
        "EXEC_DEFAULT", group_index=slot, vg_name="Painted")
    bpy.ops.object.mode_set(mode="OBJECT")
    values = np.empty(10, dtype=np.float32)
    hair.data.attributes["Painted"].data.foreach_get("value", values)
    rows = {row["index"]: round(row["weight"], 4) for row in read["vertices"]}
    mcp_check(result, "F_hair_selection_and_weights_are_what_create_pins",
              "FINISHED" in created
              and rows == {1: 0.25, 2: 0.5, 3: 1.0, 9: 0.75}
              and [round(float(v), 4) for v in values] == painted,
              {"read": read, "stored": values.tolist()})

    # ----- G --------------------------------------------------------
    listed = must("list_vertex_groups", {"object_name": "Hair"})
    by_name = {g["name"]: (g["vertex_count"], g["weighted"])
               for g in listed["vertex_groups"]}
    curve_listed = call("list_vertex_groups", {"object_name": "Strand"})
    mcp_check(result, "G_hair_pin_names_are_listed",
              by_name.get("Painted") == (4, True)
              and by_name.get("Roots") == (4, False)
              and listed["mesh_vertex_count"] == 10
              and curve_listed.get("status") == "error",
              {"listed": listed, "curve": curve_listed})

    # ----- D (last: opening a file ends this session's scene) --------
    mcp_mod.stop_mcp_server()
    path = os.path.join(tempfile.mkdtemp(), "pins.blend")
    # Only the keyframed pin: the others would add tracks of their own.
    models.get_group_by_uuid(scene, rod).reset_to_defaults()
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    scene = bpy.context.scene
    shipped = lift()
    mcp_check(result, "D_reopened_file_ships_the_keyframes",
              shipped == 1.0, {"lift": shipped})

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
