# File: scenarios/bl_mcp_selected_rows.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The panel's selection across MCP calls, and the conversion's refusals.
#
# Several tools run a panel operator that acts on the selected list row or
# pulldown choice, so they select what they name first. A call that is refused
# or fails must leave that selection where the artist put it. Each operator is
# made to answer CANCELLED, which is the one way to reach the failure after the
# selection has moved for every tool alike.
#
# Assertions:
#   A. ``a_failed_operator_leaves_the_selection`` -- every such tool reports an
#      error and the pin row, the object row and the velocity pulldown read as
#      before.
#   B. ``a_successful_call_selects_what_it_named`` -- with the operators back,
#      the pin clipboard and the pin move select as the panel's click does.
#   C. ``copy_of_no_velocity_keyframe_is_refused`` -- the button is greyed for
#      an object with none; the tool and the operator refuse, the clipboard
#      keeps what it held and the pulldown does not move.
#   D. ``conversion_refuses_what_it_cannot_fill`` -- a mesh whose modifiers
#      leave no face, a zero scale and an open Edit Mode are refused by the
#      button and the tool with a reason, not a traceback, and the mesh keeps
#      its faces; a plain cube converts.
#   E. ``pin_cache_status_is_the_pins_own`` -- a Hair Curves pin with a cache
#      reads has_cache and its frame count, and a pin added again under the
#      name of a removed one reads neither from the file left behind.
#   F. ``a_refused_snap_leaves_the_pulldowns`` -- a pair the operator cannot
#      stitch and a curve the pulldowns do not list are refused by name, and
#      both Snap pulldowns read as before.
#   G. ``an_empty_hair_object_takes_the_roots_pin`` -- the panel's Add on a
#      Hair Curves object with no curve adds the pin its pulldown offers.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# Drives the in-process MCP server and never steps the solver.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS runners block loopback HTTP to Blender's in-process MCP server, so the
# rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [1000]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


def cube(name, x):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, 0, 0))
    bpy.context.object.name = name
    return bpy.context.object


try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    cube("CubeA", 0)
    cube("CubeB", 3)

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    groups = importlib.import_module(pkg + ".models.groups")
    scene = bpy.context.scene

    def rna(uuid):
        slot = groups.get_group_slot_index(scene, uuid)
        return getattr(groups.get_addon_data(scene), "object_group_%d" % slot)

    shell = call("create_group")["group_uuid"]
    call("set_group_type", {"group_uuid": shell, "type": "SHELL"})
    call("add_objects_to_group",
         {"group_uuid": shell, "object_names": ["CubeA", "CubeB"]})
    for name, indices in (("One", [0]), ("Two", [1])):
        call("create_vertex_group",
             {"object_name": "CubeA", "name": name, "indices": indices})
        call("add_pin_vertex_group",
             {"group_uuid": shell, "vertex_group_identifier": "CubeA::" + name})
    call("add_velocity_keyframe",
         {"group_uuid": shell, "object_name": "CubeA", "frame": 3,
          "direction": [1, 0, 0], "speed": 1.0})
    result["phases"].append((time.time(), "scene_built"))

    pin = {"group_uuid": shell, "vertex_group_identifier": "CubeA::Two"}
    obj_a = {"group_uuid": shell, "object_name": "CubeA"}
    group = rna(shell)

    def selection():
        return [group.pin_vertex_groups_index, group.assigned_objects_index,
                group.velocity_object_selection]

    def park():
        group.pin_vertex_groups_index = 0
        group.assigned_objects_index = 1
        group.velocity_object_selection = group.assigned_objects[1].uuid
        return selection()

    pin_ops = importlib.import_module(pkg + ".ui.dynamics.pin_ops")
    profile_ops = importlib.import_module(pkg + ".ui.dynamics.profile_ops")
    velocity_ops = importlib.import_module(
        pkg + ".ui.dynamics.velocity_keyframe_ops")

    call("copy_pin_operations", pin)
    call("copy_velocity_keyframes", obj_a)
    cases = [
        (pin_ops.OBJECT_OT_MakePinKeyframe, "add_pin_keyframe", pin),
        (pin_ops.OBJECT_OT_DeletePinKeyframes, "delete_pin_keyframes", pin),
        (pin_ops.OBJECT_OT_MovePinVertexGroup, "move_pin_vertex_group",
         dict(pin, direction="UP")),
        (profile_ops.OBJECT_OT_CopyPinOps, "copy_pin_operations", pin),
        (profile_ops.OBJECT_OT_PastePinOps, "paste_pin_operations", pin),
        (velocity_ops.OBJECT_OT_CopyVelocityKeyframes,
         "copy_velocity_keyframes", obj_a),
        (velocity_ops.OBJECT_OT_PasteVelocityKeyframes,
         "paste_velocity_keyframes", obj_a),
    ]
    seen = {}
    for cls, tool, args in cases:
        before = park()
        kept = cls.execute
        cls.execute = lambda self, context: {"CANCELLED"}
        try:
            reply = call(tool, args)
        finally:
            cls.execute = kept
        seen[tool] = [reply.get("status"), before == selection(), selection()]
    mcp_check(result, "A_a_failed_operator_leaves_the_selection",
              len(seen) == 7
              and all(s[0] == "error" and s[1] for s in seen.values()), seen)

    park()
    copied = call("copy_pin_operations", pin)
    after_copy = group.pin_vertex_groups_index
    park()
    moved = call("move_pin_vertex_group", dict(pin, direction="UP"))
    mcp_check(result, "B_a_successful_call_selects_what_it_named",
              copied.get("status") == "success" and after_copy == 1
              and moved.get("status") == "success"
              and group.pin_vertex_groups_index == 0
              and group.pin_vertex_groups[0].name.startswith("[CubeA][Two]"),
              {"copy": copied, "after_copy": after_copy, "move": moved,
               "pins": [p.name for p in group.pin_vertex_groups]})

    group.velocity_object_selection = group.assigned_objects[0].uuid
    none = call("copy_velocity_keyframes",
                {"group_uuid": shell, "object_name": "CubeB"})
    stayed = group.velocity_object_selection == group.assigned_objects[0].uuid
    group.velocity_object_selection = group.assigned_objects[1].uuid
    slot = groups.get_group_slot_index(scene, shell)
    try:
        bpy.ops.object.copy_velocity_keyframes(group_index=slot)
        button = "copied"
    except RuntimeError as exc:
        button = str(exc)
    held = len(bpy.context.window_manager
               .velocity_keyframes_clipboard.velocity_keyframes)
    mcp_check(result, "C_copy_of_no_velocity_keyframe_is_refused",
              none.get("status") == "error"
              and "No velocity keyframe" in none.get("message", "")
              and "No velocity keyframe" in button and stayed and held == 1,
              {"tool": none, "button": button, "stayed": stayed, "held": held})

    def press(obj):
        for other in scene.objects:
            other.select_set(other == obj)
        bpy.context.view_layer.objects.active = obj
        try:
            return sorted(bpy.ops.ppf.convert_to_particle_mesh(
                "EXEC_DEFAULT", grain_radius=0.1))
        except RuntimeError as exc:
            return str(exc)

    def attempt(obj, word):
        faces = len(obj.data.polygons)
        button = press(obj)
        tool = call("convert_to_particle_mesh",
                    {"object_name": obj.name, "grain_radius": 0.1})
        obj.update_from_editmode()
        return {
            "ok": (isinstance(button, str) and word in button
                   and "Traceback" not in button
                   and tool.get("status") == "error"
                   and word in tool.get("message", "")
                   and len(obj.data.polygons) == faces),
            "button": button, "tool": tool.get("message"),
        }

    tries = {}
    masked = cube("Masked", 6)
    masked.vertex_groups.new(name="none")
    masked.modifiers.new("m", "MASK").vertex_group = "none"
    tries["masked"] = attempt(masked, "no face to fill")
    flat = cube("Flat", 9)
    flat.scale = (0.0, 1.0, 1.0)
    bpy.context.view_layer.update()
    tries["flat"] = attempt(flat, "scale is zero")
    edited = cube("Edited", 12)
    bpy.ops.object.mode_set(mode="EDIT")
    tries["edit_mode"] = attempt(edited, "Edit Mode")
    bpy.ops.object.mode_set(mode="OBJECT")
    plain = cube("Plain", 15)
    done = call("convert_to_particle_mesh",
                {"object_name": "Plain", "grain_radius": 0.1})
    mcp_check(result, "D_conversion_refuses_what_it_cannot_fill",
              all(t["ok"] for t in tries.values())
              and done.get("status") == "success"
              and done.get("grain_count", 0) > 0
              and len(plain.data.polygons) == 0,
              {"tries": tries, "plain": done})

    pc2 = importlib.import_module(pkg + ".core.pc2")
    # A saved file gives the caches a folder of their own.
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(
        tempfile.mkdtemp(), "rows.blend"))
    group = rna(shell)

    def status(identifier):
        reply = call("get_pin_deformation_status",
                     {"group_uuid": uuid, "vertex_group_identifier": identifier})
        return [reply.get("has_cache"), reply.get("frame_count")]

    uuid = call("create_group")["group_uuid"]
    call("set_group_type", {"group_uuid": uuid, "type": "ROD"})
    hair_data = bpy.data.hair_curves.new("Hair")
    hair_data.add_curves([4])
    for i, point in enumerate(hair_data.points):
        point.position = (0.0, 0.0, 0.1 * i)
    hair = bpy.data.objects.new("Hair", hair_data)
    scene.collection.objects.link(hair)
    added = [
        call("add_objects_to_group",
             {"group_uuid": uuid, "object_names": ["Hair"]}).get("message"),
        call("add_pin_vertex_group",
             {"group_uuid": uuid, "vertex_group_identifier": "Hair::tip",
              "indices": [3]}).get("message"),
    ]
    pin_item = rna(uuid).pin_vertex_groups[0]
    pc2.write_pin_anim_pc2(hair, "tip", np.zeros((3, 1, 3), np.float32), pc2.written_capture_record(hair))
    pin_ops._ensure_embedded_move_op(pin_item)
    pin_item.has_captured_anim = True
    hair_status = status("Hair::tip")

    uuid = shell
    one = {"group_uuid": shell, "vertex_group_identifier": "CubeA::One"}
    pc2.write_pin_anim_pc2(bpy.data.objects["CubeA"], "One",
                           np.zeros((3, 1, 3), np.float32), pc2.written_capture_record(bpy.data.objects["CubeA"]))
    call("remove_pin_vertex_group", one)
    call("add_pin_vertex_group", one)
    stale = status("CubeA::One")
    mcp_check(result, "E_pin_cache_status_is_the_pins_own",
              hair_status == [True, 3] and stale == [False, 0],
              {"hair": hair_status, "readded": stale, "added": added})

    state = groups.get_addon_data(scene).state
    wire = bpy.data.meshes.new("Wire")
    wire.from_pydata([(0, 0, 0), (1, 0, 0)], [], [])
    scene.collection.objects.link(bpy.data.objects.new("Wire", wire))
    curve = bpy.data.curves.new("Loop", "CURVE")
    curve.splines.new("BEZIER").bezier_points.add(2)
    scene.collection.objects.link(bpy.data.objects.new("Loop", curve))
    uuids = importlib.import_module(pkg + ".core.uuid_registry")
    state.snap_object_a = uuids.get_or_create_object_uuid(
        bpy.data.objects["CubeB"])
    state.snap_object_b = uuids.get_or_create_object_uuid(
        bpy.data.objects["CubeA"])
    parked = [state.snap_object_a, state.snap_object_b]
    snaps = {}
    for name, other in (("Wire", "CubeA"), ("CubeA", "Loop")):
        reply = call("snap_to_vertices", {"object_a": name, "object_b": other})
        snaps[name + "-" + other] = [
            reply.get("status"), reply.get("message"),
            [state.snap_object_a, state.snap_object_b] == parked]
    mcp_check(result, "F_a_refused_snap_leaves_the_pulldowns",
              all(s[0] == "error" and s[2] and "bpy_struct" not in s[1]
                  for s in snaps.values())
              and "Loop" in snaps["CubeA-Loop"][1], snaps)

    bald = call("create_group")["group_uuid"]
    call("set_group_type", {"group_uuid": bald, "type": "ROD"})
    scene.collection.objects.link(
        bpy.data.objects.new("Bald", bpy.data.hair_curves.new("Bald")))
    call("add_objects_to_group", {"group_uuid": bald, "object_names": ["Bald"]})
    try:
        pressed = sorted(bpy.ops.object.add_pin_vertex_group(
            group_index=groups.get_group_slot_index(scene, bald)))
    except RuntimeError as exc:
        pressed = str(exc)
    pins = [p.name for p in rna(bald).pin_vertex_groups]
    mcp_check(result, "G_an_empty_hair_object_takes_the_roots_pin",
              pressed == ["FINISHED"] and pins == ["[Bald][Roots]"],
              {"pressed": pressed, "pins": pins})

    call("clear_solver")
    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = (
    ml.MCP_LIB
    + "\nimport importlib\nimport os\nimport tempfile\nimport traceback\n"
    + "import numpy as np\n"
    + _DRIVER_BODY
)


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
