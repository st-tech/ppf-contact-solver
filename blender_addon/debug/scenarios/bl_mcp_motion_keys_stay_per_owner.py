# File: scenarios/bl_mcp_motion_keys_stay_per_owner.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A pin's keyframed or written motion is that pin's alone, and an object's
# cache switch keys are that object's alone.
#
# Delete All Keyframes (MCP delete_pin_keyframes) used to remove every vertex
# position curve of every slot of the mesh's action: the track of another pin
# on the same mesh went with it while that pin kept its EMBEDDED_MOVE row, so
# it claimed a keyframed motion it no longer had and refused operations, and
# the curves of another mesh sharing the action went too. Make Keyframe set
# that other mesh's keys to LINEAR. The panel's Delete All Keyframes also
# dropped the row of a captured pin, which leaves the capture stored and
# driving nothing (MCP refused that). set_pin_animation and Pin.set_animation
# wrote a pin's animation while a capture of that pin was running, which then
# wrote its own over it.
#
#   A. delete_keeps_the_other_pins_track: two pins of one mesh keyed on
#      their own vertices; deleting one leaves the other's curves, values and
#      row, and only the deleted pin is freed for operations.
#   B. a_shared_vertex_frees_an_emptied_pin: a pin whose every vertex the
#      deleted pin also holds is left with no key, so its row goes too and an
#      operation is accepted on it.
#   C. another_mesh_on_the_action_is_untouched: a mesh sharing the action
#      under its own slot keeps its BEZIER keys through Make Keyframe and its
#      curves through Delete All Keyframes on the first mesh.
#   D. panel_delete_refuses_a_captured_pin: the operator is CANCELLED on a
#      pin given an animation, keeping the row and the capture.
#   E. animation_write_waits_for_a_capture: set_pin_animation and
#      Pin.set_animation are refused while a pin capture runs, writing
#      nothing; once it ends both are accepted.
#   F. cache_switch_keys_stay_per_object: two objects sharing an object
#      action each keep their own cache visibility keys (the lead-in switch of
#      a solve's Starting Frame) when the other's are written or removed;
#      writing one object's used to remove the other's, so the heal pass
#      rewrote them in turn.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
PLATFORMS = ("linux", "win32")
BACKENDS = ("real",)


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

import re

VERTEX_CO = re.compile(r"vertices\[(\d+)\]\.co$")


def build_grid(name, x):
    coords = [(x + col * 0.5, row * 0.5, 0.0) for row in range(3) for col in range(3)]
    faces = [
        (row * 3 + col, row * 3 + col + 1, row * 3 + col + 4, row * 3 + col + 3)
        for row in range(2)
        for col in range(2)
    ]
    mesh = bpy.data.meshes.new(name + "Data")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    mesh.from_pydata(coords, [], faces)
    mesh.update()
    return obj


def own_curves(obj):
    # {vertex: [(frame, value, interpolation)...] of axis z} read from the
    # slot that animates this mesh, straight off Blender.
    anim = obj.data.animation_data
    if anim is None or anim.action is None or anim.action_slot is None:
        return {}
    out = {}
    for layer in anim.action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(anim.action_slot)
            if bag is None:
                continue
            for fc in bag.fcurves:
                m = VERTEX_CO.match(fc.data_path)
                if m is None or fc.array_index != 2:
                    continue
                out[int(m.group(1))] = [
                    (int(round(p.co[0])), round(float(p.co[1]), 4), p.interpolation)
                    for p in fc.keyframe_points
                ]
    return out


try:
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    pc = __import__(pkg + ".ui.dynamics.pin_capture_ops",
                    fromlist=["start_capture_for_pins"])
    api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    for existing in list(bpy.data.objects):
        bpy.data.objects.remove(existing, do_unlink=True)
    scene = bpy.context.scene
    sheet = build_grid("Sheet", 0.0)
    overlap = build_grid("Overlap", 3.0)
    first = build_grid("First", 6.0)
    second = build_grid("Second", 9.0)
    waved = build_grid("Waved", 12.0)
    waved.modifiers.new("Wave", "WAVE")

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    counter = [0]

    def call(tool, **arguments):
        counter[0] += 1
        payload, _raw = mcp_tool(pkg, url, tool, arguments, request_id=counter[0])
        return payload

    def must(tool, **arguments):
        payload = call(tool, **arguments)
        if payload.get("status") != "success":
            raise RuntimeError("%s: %r" % (tool, payload))
        return payload

    uuid = must("create_group", name="Keyed", type="SHELL")["group_uuid"]
    must("add_objects_to_group", group_uuid=uuid,
         object_names=["Sheet", "Overlap", "First", "Second", "Waved"])
    for obj_name, vg, indices in (
        ("Sheet", "Left", [0, 3]), ("Sheet", "Right", [2, 5]),
        ("Overlap", "Wide", [0, 1, 2]), ("Overlap", "Inner", [1, 2]),
        ("First", "Row", [0, 1]), ("Waved", "Held", [0, 1]),
    ):
        must("create_vertex_group", object_name=obj_name, name=vg, indices=indices)
        must("add_pin_vertex_group", group_uuid=uuid,
             vertex_group_identifier=obj_name + "::" + vg)

    def key(identifier, frame, z):
        scene.frame_set(frame)
        obj_name, vg = identifier.split("::")
        obj = bpy.data.objects[obj_name]
        for index in groups_vertices(obj, vg):
            obj.data.vertices[index].co.z = z
        obj.data.update()
        return must("add_pin_keyframe", group_uuid=uuid,
                    vertex_group_identifier=identifier)

    def groups_vertices(obj, vg):
        group_index = obj.vertex_groups[vg].index
        return [v.index for v in obj.data.vertices
                if any(e.group == group_index for e in v.groups)]

    def ops(identifier):
        listed = must("list_pin_operations", group_uuid=uuid,
                      vertex_group_identifier=identifier)
        return [entry.get("op_type") for entry in listed.get("operations") or []]

    def move(identifier):
        return call("add_pin_operation", group_uuid=uuid,
                    vertex_group_identifier=identifier, op_type="MOVE_BY",
                    delta=[0.0, 0.0, 1.0], frame_start=1, frame_end=10)

    def delete(identifier):
        return call("delete_pin_keyframes", group_uuid=uuid,
                    vertex_group_identifier=identifier)

    # ----- A. two pins of one mesh -----------------------------------
    key("Sheet::Left", 5, 0.25)
    key("Sheet::Right", 9, 0.5)
    right_before = {v: own_curves(sheet)[v] for v in (2, 5)}
    deleted = delete("Sheet::Left")
    curves = own_curves(sheet)
    freed = move("Sheet::Left")
    held = move("Sheet::Right")
    mcp_check(
        result, "A_delete_keeps_the_other_pins_track",
        deleted.get("status") == "success"
        and sorted(curves) == [2, 5]
        and {v: curves[v] for v in (2, 5)} == right_before
        and ops("Sheet::Right") == ["EMBEDDED_MOVE"]
        and freed.get("status") == "success"
        and ops("Sheet::Left") == ["MOVE_BY"]
        and held.get("status") == "error",
        {"deleted": deleted, "curves": curves, "right_before": right_before,
         "right_ops": ops("Sheet::Right"), "freed": freed, "held": held})

    # ----- B. a pin all of whose vertices the deleted pin holds -------
    key("Overlap::Wide", 5, 0.25)
    key("Overlap::Inner", 9, 0.5)
    deleted = delete("Overlap::Wide")
    inner_op = move("Overlap::Inner")
    mcp_check(
        result, "B_a_shared_vertex_frees_an_emptied_pin",
        deleted.get("status") == "success"
        and own_curves(overlap) == {}
        and ops("Overlap::Wide") == []
        and inner_op.get("status") == "success"
        and ops("Overlap::Inner") == ["MOVE_BY"],
        {"deleted": deleted, "curves": own_curves(overlap),
         "wide": ops("Overlap::Wide"), "inner_op": inner_op,
         "inner": ops("Overlap::Inner")})

    # ----- C. a second mesh on the same action -----------------------
    key("First::Row", 3, 0.0)
    second.data.animation_data_create()
    second.data.animation_data.action = first.data.animation_data.action
    v = second.data.vertices[4]
    v.keyframe_insert(data_path="co", frame=2)
    v.co.z = 1.0
    v.keyframe_insert(data_path="co", frame=20)
    for fc in [f for layer in second.data.animation_data.action.layers
               for strip in layer.strips
               for f in strip.channelbag(second.data.animation_data.action_slot).fcurves]:
        for point in fc.keyframe_points:
            point.interpolation = "BEZIER"
    other_before = own_curves(second)
    key("First::Row", 8, 0.5)
    after_key = own_curves(second)
    deleted = delete("First::Row")
    after_delete = own_curves(second)
    mcp_check(
        result, "C_another_mesh_on_the_action_is_untouched",
        second.data.animation_data.action == first.data.animation_data.action
        and other_before == {4: [(2, 0.0, "BEZIER"), (20, 1.0, "BEZIER")]}
        and after_key == other_before
        and deleted.get("status") == "success"
        and own_curves(first) == {}
        and after_delete == other_before,
        {"before": other_before, "after_key": after_key,
         "deleted": deleted, "first": own_curves(first),
         "after_delete": after_delete})

    # ----- D. the panel button on a pin given an animation -------------
    n = len(first.data.vertices)
    frames = [[[0.0, 0.0, 0.1 * k]] * n for k in range(3)]
    written = must("set_pin_animation", group_uuid=uuid,
                   vertex_group_identifier="First::Row", positions=frames)
    group = groups.get_group_by_uuid(scene, uuid)
    slot = [i for i, g in enumerate(groups.iterate_object_groups(scene))
            if g == group][0]
    pin_index = [i for i, p in enumerate(group.pin_vertex_groups)
                 if p.name.endswith("[Row]")][0]
    group.pin_vertex_groups_index = pin_index
    # An operator that reports an ERROR raises it out of bpy.ops.
    try:
        status = sorted(bpy.ops.object.delete_pin_keyframes(
            "EXEC_DEFAULT", group_index=slot))
    except RuntimeError as exc:
        status = ["CANCELLED", str(exc)] if "captured motion" in str(exc) else [str(exc)]
    item = group.pin_vertex_groups[pin_index]
    mcp_check(
        result, "D_panel_delete_refuses_a_captured_pin",
        written.get("frame_count") == 3
        and status[:1] == ["CANCELLED"]
        and [o.op_type for o in item.operations] == ["EMBEDDED_MOVE"]
        and item.has_captured_anim,
        {"written": written, "status": status,
         "ops": [o.op_type for o in item.operations],
         "captured": item.has_captured_anim})

    # ----- E. writing an animation while a capture runs --------------
    held_index = [i for i, p in enumerate(group.pin_vertex_groups)
                  if p.name.endswith("[Held]")][0]
    n = len(waved.data.vertices)
    frames = [[[0.0, 0.0, 0.1 * k]] * n for k in range(4)]
    proxy = [p for p in api.get_group(uuid).get_pins()
             if p.vertex_group_name == "Held"][0]
    ok, err = pc.start_capture_for_pins(bpy.context, [(slot, held_index)])
    try:
        busy = call("set_pin_animation", group_uuid=uuid,
                    vertex_group_identifier="Waved::Held", positions=frames)
        try:
            proxy.set_animation(frames)
            busy_api = None
        except ValueError as exc:
            busy_api = str(exc)
        mid = group.pin_vertex_groups[held_index].has_captured_anim
    finally:
        pc.cleanup_pin_capture(bpy.context)
    idle = call("set_pin_animation", group_uuid=uuid,
                vertex_group_identifier="Waved::Held", positions=frames)
    idle_api = None
    try:
        proxy.set_animation(frames)
    except ValueError as exc:
        idle_api = str(exc)
    mcp_check(
        result, "E_animation_write_waits_for_a_capture",
        ok
        and busy.get("status") == "error"
        and "capture is in progress" in busy.get("message", "")
        and busy_api is not None and "capture is in progress" in busy_api
        and mid is False
        and idle.get("frame_count") == 4 and idle_api is None
        and group.pin_vertex_groups[held_index].has_captured_anim,
        {"started": [ok, err], "busy": busy, "busy_api": busy_api,
         "mid": mid, "idle": idle, "idle_api": idle_api})

    # ----- F. cache switch keys on a shared object action -------------
    pc2 = __import__(pkg + ".core.pc2", fromlist=["MODIFIER_NAME"])
    utils = __import__(pkg + ".core.utils", fromlist=["get_id_fcurves"])
    owners = []
    for name, x in (("CacheA", 20.0), ("CacheB", 23.0)):
        obj = build_grid(name, x)
        obj.modifiers.new(pc2.MODIFIER_NAME, "MESH_CACHE")
        owners.append(obj)
    cache_a, cache_b = owners
    cache_a.keyframe_insert("location", frame=1)
    cache_b.animation_data_create()
    cache_b.animation_data.action = cache_a.animation_data.action
    cache_b.keyframe_insert("location", frame=1)

    def switch_keys(obj):
        return sorted(fc.data_path.rsplit(".", 1)[1]
                      for fc in utils.get_id_fcurves(obj)
                      if fc.data_path.startswith("modifiers["))

    pc2.sync_cache_visibility_keys(cache_b, 10)
    pc2.sync_cache_visibility_keys(cache_a, 10)
    both = [switch_keys(cache_a), switch_keys(cache_b)]
    pc2.sync_cache_visibility_keys(cache_a, 1)
    after = [switch_keys(cache_a), switch_keys(cache_b)]
    mcp_check(
        result, "F_cache_switch_keys_stay_per_object",
        cache_a.animation_data.action == cache_b.animation_data.action
        and cache_a.animation_data.action_slot != cache_b.animation_data.action_slot
        and both == [["show_render", "show_viewport"]] * 2
        and after == [[], ["show_render", "show_viewport"]]
        and not pc2.needs_cache_visibility_keys(cache_b, 10),
        {"both": both, "after": after,
         "b_needs": pc2.needs_cache_visibility_keys(cache_b, 10)})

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
