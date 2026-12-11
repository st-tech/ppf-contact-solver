# File: scenarios/bl_mcp_keys_on_locked_curves.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The keyframe tools against curves and sliders Blender guards.
#
# Blender inserts no key into, and deletes none from, an F-curve whose channel
# is locked (or whose channel group is), or one baked to samples: it prints a
# warning and returns False. set_group_material_keyframe and set_scene_keyframe
# wrote the value, ignored that False and reported "Keyframed"; the value
# stood on a keyed slider and no key was there. The removals reported a key
# removed that was still there.
#
# The padlock beside a material slider disables its field and leaves the
# keyframe button beside it live, so the panel keys a locked slider at the
# value it holds. set_group_material_keyframe refused a locked slider whatever
# the value, though set_group_material_locks says it can be keyed at its
# current value.
#
#   A. locked_slider_keyed_at_held_value: friction padlocked at 0.3 is keyed
#      at 0.3 (and at 0.30000001192092896, its stored image).
#   B. locked_slider_refuses_new_value: a new value is refused, no key, the
#      slider unchanged.
#   C. locked_channel_refuses_material_key: a locked F-curve refuses a new
#      material key, the slider and the keys unchanged.
#   D. locked_channel_refuses_material_removal: the key stays.
#   E. locked_channel_refuses_scene_key_and_removal: gravity with one of its
#      three curves locked refuses a new key and a removal, gravity and its
#      keys unchanged.
#   F. locked_channel_group_refuses: a lock on the channel group counts.
#   G. sampled_curve_refuses: a curve baked to samples refuses a new key.
#   H. unlocked_curves_take_keys: with the locks off every one is accepted
#      and lands.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    import bpy
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    utils = __import__(pkg + ".core.utils", fromlist=["get_id_fcurves"])
    models = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def ok(reply):
        return isinstance(reply, dict) and reply.get("status") != "error"

    def check(name, passed, details):
        result["checks"][name] = {"ok": bool(passed), "details": details}

    scene = bpy.context.scene
    state = models.get_addon_data(scene).state
    mesh = bpy.data.meshes.new("KeysPlane")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                     [(0, 1, 2, 3)])
    obj = bpy.data.objects.new("KeysPlane", mesh)
    scene.collection.objects.link(obj)
    plane = obj.name
    gu = tool("create_group", {"name": "cloth", "type": "SHELL"})["group_uuid"]
    tool("add_objects_to_group", {"group_uuid": gu, "object_names": [plane]})
    group = models.get_active_group_by_uuid(scene, gu)

    def keys(prop_suffix):
        out = []
        for fc in utils.get_id_fcurves(scene):
            if fc.data_path.endswith(prop_suffix):
                out.extend((fc.array_index, tuple(p.co)) for p in fc.keyframe_points)
        return sorted(out)

    def curves(prop_suffix):
        return [fc for fc in utils.get_id_fcurves(scene)
                if fc.data_path.endswith(prop_suffix)]

    # A, B: the padlock.
    tool("set_group_material_properties",
         {"group_uuid": gu, "properties": {"friction": 0.3}})
    tool("set_group_material_locks", {"group_uuid": gu, "locks": {"friction": True}})
    held = tool("set_group_material_keyframe", {
        "group_uuid": gu, "property_name": "friction", "frame": 5, "value": 0.3})
    held_image = tool("set_group_material_keyframe", {
        "group_uuid": gu, "property_name": "friction", "frame": 6,
        "value": 0.30000001192092896})
    check("A_locked_slider_keyed_at_held_value",
          ok(held) and ok(held_image)
          and [k[1][0] for k in keys(".friction")] == [5.0, 6.0],
          {"replies": [held, held_image], "keys": keys(".friction")})
    moved = tool("set_group_material_keyframe", {
        "group_uuid": gu, "property_name": "friction", "frame": 7, "value": 0.4})
    check("B_locked_slider_refuses_new_value",
          not ok(moved) and abs(group.friction - 0.3) < 1e-6
          and [k[1][0] for k in keys(".friction")] == [5.0, 6.0],
          {"reply": moved, "friction": group.friction, "keys": keys(".friction")})
    tool("set_group_material_locks", {"group_uuid": gu, "locks": {"friction": False}})

    # C, D: a locked channel.
    for fc in curves(".friction"):
        fc.lock = True
    before_keys = keys(".friction")
    before_value = group.friction
    added = tool("set_group_material_keyframe", {
        "group_uuid": gu, "property_name": "friction", "frame": 9, "value": 0.7})
    check("C_locked_channel_refuses_material_key",
          not ok(added) and "locked" in str(added.get("message"))
          and group.friction == before_value and keys(".friction") == before_keys,
          {"reply": added, "friction": group.friction, "keys": keys(".friction")})
    removed = tool("remove_group_material_keyframe", {
        "group_uuid": gu, "property_name": "friction", "frame": 5})
    check("D_locked_channel_refuses_material_removal",
          not ok(removed) and keys(".friction") == before_keys,
          {"reply": removed, "keys": keys(".friction")})
    for fc in curves(".friction"):
        fc.lock = False

    # E: one of gravity's three curves locked.
    tool("set_scene_keyframe", {"setting": "gravity", "frame": 3,
                                "vector": [0.0, 0.0, -9.0]})
    for fc in curves(".gravity_3d"):
        fc.lock = fc.array_index == 2
    g_keys = keys(".gravity_3d")
    g_value = tuple(state.gravity_3d)
    g_added = tool("set_scene_keyframe", {"setting": "gravity", "frame": 6,
                                          "vector": [0.0, 0.0, -5.0]})
    g_removed = tool("remove_scene_keyframe", {"setting": "gravity", "frame": 3})
    check("E_locked_channel_refuses_scene_key_and_removal",
          not ok(g_added) and not ok(g_removed)
          and keys(".gravity_3d") == g_keys and tuple(state.gravity_3d) == g_value,
          {"replies": [g_added, g_removed], "keys": keys(".gravity_3d"),
           "gravity": tuple(state.gravity_3d)})
    for fc in curves(".gravity_3d"):
        fc.lock = False

    # F: the channel group's lock.
    tool("set_scene_keyframe", {"setting": "air_density", "frame": 3, "value": 0.002})
    air = curves(".air_density")[0]
    bag_group = air.group
    if bag_group is None:
        bag = None
        ad = scene.animation_data
        for layer in ad.action.layers:
            for strip in layer.strips:
                bag = strip.channelbag(ad.action_slot)
        bag_group = bag.groups.new("locked")
        air.group = bag_group
    bag_group.lock = True
    a_keys = keys(".air_density")
    a_value = state.air_density
    a_added = tool("set_scene_keyframe", {"setting": "air_density", "frame": 8,
                                          "value": 0.004})
    check("F_locked_channel_group_refuses",
          not ok(a_added) and keys(".air_density") == a_keys
          and state.air_density == a_value,
          {"reply": a_added, "keys": keys(".air_density")})
    bag_group.lock = False

    # G: a curve baked to samples.
    tool("set_group_material_keyframe", {
        "group_uuid": gu, "property_name": "bend", "frame": 2, "value": 2.0})
    tool("set_group_material_keyframe", {
        "group_uuid": gu, "property_name": "bend", "frame": 4, "value": 3.0})
    bend = curves(".bend")[0]
    bend.convert_to_samples(2, 4)
    b_value = group.bend
    b_added = tool("set_group_material_keyframe", {
        "group_uuid": gu, "property_name": "bend", "frame": 8, "value": 5.0})
    check("G_sampled_curve_refuses",
          not ok(b_added) and group.bend == b_value
          and len(curves(".bend")[0].keyframe_points) == 0,
          {"reply": b_added, "bend": group.bend})

    # H: the accept side.
    accepted = [
        tool("set_group_material_keyframe", {
            "group_uuid": gu, "property_name": "friction", "frame": 9, "value": 0.7}),
        tool("remove_group_material_keyframe", {
            "group_uuid": gu, "property_name": "friction", "frame": 5}),
        tool("set_scene_keyframe", {"setting": "gravity", "frame": 6,
                                    "vector": [0.0, 0.0, -5.0]}),
        tool("remove_scene_keyframe", {"setting": "gravity", "frame": 3}),
        tool("set_scene_keyframe", {"setting": "air_density", "frame": 8,
                                    "value": 0.004}),
    ]
    check("H_unlocked_curves_take_keys",
          all(ok(a) for a in accepted)
          and [k[1][0] for k in keys(".friction")] == [6.0, 9.0]
          and sorted({k[1][0] for k in keys(".gravity_3d")}) == [6.0]
          and [k[1][0] for k in keys(".air_density")] == [3.0, 8.0],
          {"replies": accepted, "friction": keys(".friction"),
           "gravity": keys(".gravity_3d"), "air": keys(".air_density")})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
