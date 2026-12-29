# File: scenarios/bl_mcp_zero_direction_pairs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A zero-length direction or axis carrying a nonzero magnitude, over MCP.
#
# Transfer cannot normalize a zero vector, so it refuses a velocity, spin,
# wind or Max Towards direction of zero length paired with a magnitude. The
# panel stores that shape as the in-between state of typing one field after
# the other, and Transfer is where it is caught. An MCP call sets a whole state
# at once, so MCP refuses the call that would leave one, judged on the state
# the call results in, as set_object_locks does for its axes.
#
# Every site gets three calls where it has a magnitude: a zero vector with a
# zero magnitude (accepted), a zero vector with a magnitude (refused), and a
# nonzero vector (accepted). A refused call is read back from Blender to have
# written nothing: the add-on's state of the scene and every keyframe point of
# the scene's curves are compared before and after. An accepted one is read
# back from the stored property.
#
# Sites: add/set_velocity_keyframe (direction with speed, CUSTOM axis with
# angular speed), add/set_static_op (Spin axis), add/set_pin_operation (Spin
# axis, Max Towards direction of a Spin and a Scale), set_scene_parameters
# (wind), add_dynamic_param_keyframe (wind), set_scene_keyframe and
# remove_scene_keyframe (wind curves, interpolation included),
# paste_velocity_keyframes and paste_pin_operations (a clipboard copied from a
# panel-made in-between state) and load_profile (PIN and SCENE entries, a
# wall normal included). The last check runs core.direction_pairs'
# scene audit, which the fuzzer reads around every accepted call, on a
# panel-made in-between state and on the clean scene.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

import json, os, tempfile

try:
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    utils = __import__(pkg + ".core.utils", fromlist=["get_id_fcurves"])
    pairs = __import__(pkg + ".core.direction_pairs", fromlist=["scene_refusals"])

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for name, z in (("Cube", 0.0), ("Cube2", 3.0)):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, z))
        obj = bpy.context.active_object
        obj.name = name
        obj.vertex_groups.new(name="pin").add([0, 1], 1.0, "REPLACE")
    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0.0, 0.0, -2.0))
    bpy.context.active_object.name = "Floor"

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    ids = [100]

    def call(tool_name, **arguments):
        ids[0] += 1
        payload, _raw = mcp_tool(pkg, url, tool_name, arguments, request_id=ids[0])
        return payload

    def state():
        return groups.get_addon_data(bpy.context.scene).state

    def rna(obj, depth=0):
        if depth > 6:
            return None
        out = {}
        for p in obj.bl_rna.properties:
            k = p.identifier
            if k == "rna_type":
                continue
            v = getattr(obj, k)
            if p.type == "POINTER":
                out[k] = None if v is None or isinstance(v, bpy.types.ID) else rna(v, depth + 1)
            elif p.type == "COLLECTION":
                out[k] = [rna(i, depth + 1) for i in v]
            elif hasattr(v, "__len__") and not isinstance(v, str):
                out[k] = [round(float(x), 6) if isinstance(x, float) else x for x in v]
            elif isinstance(v, set):
                out[k] = sorted(v)
            else:
                out[k] = round(v, 6) if isinstance(v, float) else v
        return out

    def snapshot():
        scene = bpy.context.scene
        curves = {
            "%s[%d]" % (fc.data_path, fc.array_index): [
                [list(kp.co), list(kp.handle_left), list(kp.handle_right),
                 kp.handle_left_type, kp.handle_right_type, kp.interpolation]
                for kp in fc.keyframe_points]
            for fc in utils.get_id_fcurves(scene)
        }
        return json.dumps({"addon": rna(groups.get_addon_data(scene)),
                           "curves": curves,
                           "actions": sorted(a.name for a in bpy.data.actions)},
                          sort_keys=True, default=str)

    def refused(label, tool_name, needle, **arguments):
        before = snapshot()
        reply = call(tool_name, **arguments)
        after = snapshot()
        message = reply.get("message") or ""
        mcp_check(result, "refuse_" + label,
                  reply.get("status") == "error" and needle in message
                  and "Nothing was written" in message,
                  {"status": reply.get("status"), "message": message[:400]})
        mcp_check(result, "refused_wrote_nothing_" + label, before == after,
                  {"changed": before != after})

    def accepted(label, tool_name, readback, expected, **arguments):
        reply = call(tool_name, **arguments)
        got = readback()
        mcp_check(result, "accept_" + label,
                  reply.get("status") == "success" and got == expected,
                  {"status": reply.get("status"),
                   "message": (reply.get("message") or "")[:300],
                   "stored": got, "expected": expected})

    def made(reply, what):
        if reply.get("status") != "success":
            raise RuntimeError("%s: %r" % (what, reply))
        return reply

    S = made(call("create_group", name="S", type="SOLID"), "create S")["group_uuid"]
    T = made(call("create_group", name="T", type="STATIC"), "create T")["group_uuid"]
    made(call("add_objects_to_group", group_uuid=S, object_names=["Cube", "Cube2"]), "add S")
    made(call("add_objects_to_group", group_uuid=T, object_names=["Floor"]), "add T")
    for pin in ("Cube::pin", "Cube2::pin"):
        made(call("add_pin_vertex_group", group_uuid=S, vertex_group_identifier=pin), pin)

    def group(uuid):
        return groups.get_active_group_by_uuid(bpy.context.scene, uuid)

    def assigned(uuid, name):
        return next(a for a in group(uuid).assigned_objects if a.name == name)

    def pin_item(name):
        return next(p for p in group(S).pin_vertex_groups
                    if p.name == "[%s][pin]" % name)

    def vec(v):
        return [round(float(c), 6) for c in v]

    def kfs():
        return [(k.frame, vec(k.direction), round(k.speed, 6), k.angular_axis,
                 vec(k.angular_axis_custom), round(k.angular_speed, 6),
                 k.enable_angular)
                for k in assigned(S, "Cube").velocity_keyframes]

    # ----- velocity keyframes: direction with speed -----------------
    VK = dict(group_uuid=S, object_name="Cube")
    refused("velocity_add_zero_direction", "add_velocity_keyframe", "direction",
            frame=2, direction=[0, 0, 0], speed=1.0, **VK)
    accepted("velocity_add_zero_direction_zero_speed", "add_velocity_keyframe", kfs,
             [(2, [0, 0, 0], 0.0, "PC3", [0, 0, 1], 0.0, False)],
             frame=2, direction=[0, 0, 0], speed=0.0, **VK)
    # A direction too small for the setting's single precision is the zero it
    # is stored as: 1e-160 squares to a nonzero double but reads back as 0.
    refused("velocity_add_subnormal_direction", "add_velocity_keyframe", "direction",
            frame=4, direction=[1e-160, 0, 0], speed=1.0, **VK)
    refused("velocity_set_speed_over_zero_direction", "set_velocity_keyframe",
            "direction", index=0, speed=2.0, **VK)
    accepted("velocity_set_direction_and_speed", "set_velocity_keyframe", kfs,
             [(2, [1, 0, 0], 2.0, "PC3", [0, 0, 1], 0.0, False)],
             index=0, speed=2.0, direction=[1, 0, 0], **VK)
    # ----- velocity keyframes: CUSTOM axis with angular speed -------
    refused("velocity_set_zero_custom_axis", "set_velocity_keyframe",
            "angular_axis_custom", index=0, enable_angular=True,
            angular_axis="CUSTOM", angular_axis_custom=[0, 0, 0],
            angular_speed=30.0, **VK)
    accepted("velocity_set_zero_custom_axis_zero_speed", "set_velocity_keyframe", kfs,
             [(2, [1, 0, 0], 2.0, "CUSTOM", [0, 0, 0], 0.0, True)],
             index=0, enable_angular=True, angular_axis="CUSTOM",
             angular_axis_custom=[0, 0, 0], angular_speed=0.0, **VK)
    accepted("velocity_set_custom_axis_and_speed", "set_velocity_keyframe", kfs,
             [(2, [1, 0, 0], 2.0, "CUSTOM", [0, 1, 0], 30.0, True)],
             index=0, angular_axis_custom=[0, 1, 0], angular_speed=30.0, **VK)
    refused("velocity_add_zero_custom_axis", "add_velocity_keyframe",
            "angular_axis_custom", frame=3, direction=[1, 0, 0], speed=1.0,
            angular_axis="CUSTOM", angular_axis_custom=[0, 0, 0],
            angular_speed=10.0, **VK)

    # ----- STATIC Spin axis ----------------------------------------
    def static_ops():
        return [(o.op_type, vec(o.spin_axis), round(o.spin_angular_velocity, 6))
                for o in assigned(T, "Floor").static_ops]
    SO = dict(group_uuid=T, object_name="Floor")
    refused("static_add_zero_axis", "add_static_op", "spin_axis",
            op_type="SPIN", spin_axis=[0, 0, 0], **SO)
    accepted("static_add_zero_axis_zero_velocity", "add_static_op", static_ops,
             [("SPIN", [0, 0, 0], 0.0)],
             op_type="SPIN", spin_axis=[0, 0, 0], spin_angular_velocity=0.0, **SO)
    refused("static_set_velocity_over_zero_axis", "set_static_op", "spin_axis",
            index=0, spin_angular_velocity=10.0, **SO)
    accepted("static_set_axis_and_velocity", "set_static_op", static_ops,
             [("SPIN", [0, 1, 0], 10.0)],
             index=0, spin_axis=[0, 1, 0], spin_angular_velocity=10.0, **SO)

    # ----- pin Spin axis and Max Towards direction -----------------
    def pin_ops():
        return [(o.op_type, vec(o.spin_axis), round(o.spin_angular_velocity, 6),
                 o.spin_center_mode, vec(o.spin_center_direction),
                 o.scale_center_mode, vec(o.scale_center_direction))
                for o in pin_item("Cube").operations]
    PO = dict(group_uuid=S, vertex_group_identifier="Cube::pin")
    refused("pin_add_zero_spin_axis", "add_pin_operation", "spin_axis",
            op_type="SPIN", spin_axis=[0, 0, 0], **PO)
    accepted("pin_add_zero_spin_axis_zero_velocity", "add_pin_operation", pin_ops,
             [("SPIN", [0, 0, 0], 0.0, "CENTROID", [0, 0, -1], "CENTROID", [0, 0, -1])],
             op_type="SPIN", spin_axis=[0, 0, 0], spin_angular_velocity=0.0, **PO)
    refused("pin_set_velocity_over_zero_axis", "set_pin_operation", "spin_axis",
            index=0, spin_angular_velocity=5.0, **PO)
    accepted("pin_set_axis_and_velocity", "set_pin_operation", pin_ops,
             [("SPIN", [1, 0, 0], 5.0, "CENTROID", [0, 0, -1], "CENTROID", [0, 0, -1])],
             index=0, spin_axis=[1, 0, 0], spin_angular_velocity=5.0, **PO)
    refused("pin_set_zero_spin_max_towards", "set_pin_operation",
            "spin_center_direction", index=0, spin_center_mode="MAX_TOWARDS",
            spin_center_direction=[0, 0, 0], **PO)
    refused("pin_add_zero_scale_max_towards", "add_pin_operation",
            "scale_center_direction", op_type="SCALE",
            scale_center_direction=[0, 0, 0], **PO)
    accepted("pin_add_scale_max_towards", "add_pin_operation",
             lambda: pin_ops()[0],
             ("SCALE", [1, 0, 0], 360.0, "CENTROID", [0, 0, -1], "MAX_TOWARDS", [0, 0, 1]),
             op_type="SCALE", scale_center_direction=[0, 0, 1], **PO)
    refused("pin_set_zero_scale_max_towards", "set_pin_operation",
            "scale_center_direction", index=0, scale_center_direction=[0, 0, 0], **PO)

    # ----- scene wind ----------------------------------------------
    def wind():
        return (vec(state().wind_direction), round(state().wind_strength, 6))
    refused("wind_zero_direction", "set_scene_parameters", "wind_direction",
            wind_direction=[0, 0, 0], wind_strength=3.0)
    accepted("wind_zero_direction_zero_strength", "set_scene_parameters", wind,
             ([0, 0, 0], 0.0), wind_direction=[0, 0, 0], wind_strength=0.0)
    refused("wind_strength_over_zero_direction", "set_scene_parameters",
            "wind_direction", wind_strength=3.0)
    accepted("wind_direction_and_strength", "set_scene_parameters", wind,
             ([1, 0, 0], 3.0), wind_direction=[1, 0, 0], wind_strength=3.0)

    # ----- the scene-parameter keyframe list's wind ----------------
    made(call("add_dynamic_param", param_type="WIND"), "add WIND")
    schedule = __import__(pkg + ".core.scene_schedule", fromlist=["keyframes"])
    def wind_list():
        return [(k["frame"], vec(k["wind_direction"]), round(k["wind_strength"], 6))
                for k in schedule.keyframes(bpy.context.scene, state(), "WIND")][1:]
    refused("wind_list_zero_direction", "add_dynamic_param_keyframe",
            "wind_direction", param_type="WIND", frame=5,
            wind_direction=[0, 0, 0], wind_strength=2.0)
    accepted("wind_list_zero_direction_zero_strength", "add_dynamic_param_keyframe",
             wind_list, [(5, [0, 0, 0], 0.0)], param_type="WIND", frame=5,
             wind_direction=[0, 0, 0], wind_strength=0.0)
    accepted("wind_list_direction_and_strength", "add_dynamic_param_keyframe",
             wind_list, [(5, [0, 0, 0], 0.0), (7, [0, 1, 0], 2.0)],
             param_type="WIND", frame=7, wind_direction=[0, 1, 0], wind_strength=2.0)
    made(call("remove_dynamic_param", param_type="WIND"), "remove WIND")

    # ----- keyframed wind: keys and the curve between them ---------
    def keys(setting):
        return [(k["frame"], [round(c, 6) for c in k["value"]] if isinstance(k["value"], list)
                 else round(k["value"], 6))
                for k in call("list_scene_keyframes")["keyframes"].get(setting, [])]
    made(call("set_scene_keyframe", setting="wind_direction", frame=1, vector=[1, 0, 0]), "key dir")
    made(call("set_scene_keyframe", setting="wind_strength", frame=1, value=3.0), "key str")
    refused("wind_key_zero_direction", "set_scene_keyframe", "wind_direction",
            setting="wind_direction", frame=20, vector=[0, 0, 0])
    made(call("set_scene_keyframe", setting="wind_strength", frame=20, value=0.0), "key str 0")
    accepted("wind_key_zero_direction_zero_strength", "set_scene_keyframe",
             lambda: keys("wind_direction"), [(1.0, [1, 0, 0]), (20.0, [0, 0, 0])],
             setting="wind_direction", frame=20, vector=[0, 0, 0])
    refused("wind_key_removal_leaves_strength", "remove_scene_keyframe",
            "wind_direction", setting="wind_strength", frame=20)
    # Keyed from +X at frame 1 to -X at frame 11 the curve crosses zero
    # between the keys, where the strength curve is not zero.
    refused("wind_key_curve_crosses_zero", "set_scene_keyframe", "wind_direction",
            setting="wind_direction", frame=11, vector=[-1, 0, 0])
    accepted("wind_key_direction", "set_scene_keyframe",
             lambda: keys("wind_direction"),
             [(1.0, [1, 0, 0]), (11.0, [0, 1, 0]), (20.0, [0, 0, 0])],
             setting="wind_direction", frame=11, vector=[0, 1, 0])

    # ----- clipboards copied from the panel's in-between state -----
    cube_kf = assigned(S, "Cube").velocity_keyframes[0]
    cube_kf.direction = (0.0, 0.0, 0.0)  # the panel stores it, as typed
    audit_dirty = pairs.scene_refusals(bpy.context.scene)
    made(call("copy_velocity_keyframes", group_uuid=S, object_name="Cube"), "copy kf")
    refused("paste_velocity_zero_direction", "paste_velocity_keyframes", "direction",
            group_uuid=S, object_name="Cube2")
    cube_kf.direction = (1.0, 0.0, 0.0)
    made(call("copy_velocity_keyframes", group_uuid=S, object_name="Cube"), "copy kf 2")
    accepted("paste_velocity", "paste_velocity_keyframes",
             lambda: [vec(k.direction) for k in assigned(S, "Cube2").velocity_keyframes],
             [[1, 0, 0]], group_uuid=S, object_name="Cube2")

    spin = pin_item("Cube").operations[1]
    spin.spin_axis = (0.0, 0.0, 0.0)  # the panel stores it, as typed
    made(call("copy_pin_operations", group_uuid=S, vertex_group_identifier="Cube::pin"), "copy ops")
    refused("paste_pin_zero_spin_axis", "paste_pin_operations", "spin_axis",
            group_uuid=S, vertex_group_identifier="Cube2::pin")
    spin.spin_axis = (1.0, 0.0, 0.0)

    # ----- profiles ------------------------------------------------
    folder = tempfile.mkdtemp(prefix="ppf_zero_dir_")
    pin_path = os.path.join(folder, "pin.toml")
    with open(pin_path, "w", encoding="utf-8") as f:
        f.write('[bad]\n[[bad.operations]]\nop_type = "SPIN"\n'
                'spin_axis = [0.0, 0.0, 0.0]\nspin_angular_velocity = 90.0\n\n'
                '[still]\n[[still.operations]]\nop_type = "SPIN"\n'
                'spin_axis = [0.0, 0.0, 0.0]\nspin_angular_velocity = 0.0\n')
    refused("profile_pin_zero_spin_axis", "load_profile", "spin_axis",
            kind="PIN", name="bad", group_uuid=S,
            vertex_group_identifier="Cube2::pin", path=pin_path)
    accepted("profile_pin_zero_spin_axis_zero_velocity", "load_profile",
             lambda: [(o.op_type, vec(o.spin_axis), o.spin_angular_velocity)
                      for o in pin_item("Cube2").operations],
             [("SPIN", [0, 0, 0], 0.0)], kind="PIN", name="still", group_uuid=S,
             vertex_group_identifier="Cube2::pin", path=pin_path)
    # Unkeyed in an order no step of which leaves a zero direction with a
    # strength.
    for setting, frame in (("wind_direction", 20), ("wind_direction", 1),
                           ("wind_direction", 11), ("wind_strength", 1),
                           ("wind_strength", 20)):
        made(call("remove_scene_keyframe", setting=setting, frame=frame),
             "unkey %s %d" % (setting, frame))
    scene_path = os.path.join(folder, "scene.toml")
    with open(scene_path, "w", encoding="utf-8") as f:
        f.write('[bad]\nwind_direction = [0.0, 0.0, 0.0]\nwind_strength = 4.0\n\n'
                '[wall]\nwind_strength = 0.0\n[[wall.colliders]]\n'
                'collider_type = "WALL"\nname = "W"\nposition = [0.0, 0.0, 0.0]\n'
                'normal = [0.0, 0.0, 0.0]\n\n'
                '[good]\nwind_direction = [0.0, 0.0, 1.0]\nwind_strength = 4.0\n')
    refused("profile_scene_zero_wind", "load_profile", "wind_direction",
            kind="SCENE", name="bad", path=scene_path)
    refused("profile_scene_zero_wall_normal", "load_profile", "normal",
            kind="SCENE", name="wall", path=scene_path)
    accepted("profile_scene_wind", "load_profile", wind, ([0, 0, 1], 4.0),
             kind="SCENE", name="good", path=scene_path)

    # ----- a wall normal below single precision ---------------------
    walls_before = len(state().invisible_colliders)
    for label, normal in (("zero", [0, 0, 0]), ("subnormal", [0, 0, 1e-160])):
        reply = call("add_invisible_wall", position=[0, 0, 0], normal=normal)
        mcp_check(result, "refuse_wall_" + label,
                  reply.get("status") == "error" and "zero vector" in (reply.get("message") or "")
                  and len(state().invisible_colliders) == walls_before,
                  {"reply": reply, "walls": len(state().invisible_colliders)})
    made(call("add_invisible_wall", position=[0, 0, 0], normal=[0, 0, 1]), "wall")
    reply = call("set_collider_properties", index=walls_before, normal=[0, 0, 1e-160])
    mcp_check(result, "refuse_wall_set_subnormal",
              reply.get("status") == "error"
              and list(state().invisible_colliders[walls_before].normal) == [0, 0, 1],
              {"reply": reply})
    made(call("remove_invisible_collider", index=walls_before), "unwall")

    # ----- the audit the fuzzer reads ------------------------------
    audit_clean = pairs.scene_refusals(bpy.context.scene)
    mcp_check(result, "audit_flags_in_between_state",
              len(audit_dirty) == 1 and "direction" in audit_dirty[0],
              {"audit": audit_dirty})
    mcp_check(result, "audit_clean_after_calls", audit_clean == [],
              {"audit": audit_clean})

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
