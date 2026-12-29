# File: scenarios/bl_mcp_key_removal_refuses_linked_action.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Calls that remove keyframes, while the action holding them is linked from
# another .blend. Blender takes the removal and the next load brings the keys
# back, so each call refuses before changing anything.
#
#   A. clear_refuses_linked_pin_keys: clear_solver and solver.clear(), with a
#      keyed pin's mesh action linked.
#   B. clear_refuses_linked_scene_keys: the same with the scene's action linked,
#      which holds the scene-setting and material keys.
#   C. group_slots_refuse_linked_keys: delete_group, delete_all_groups,
#      duplicate_group onto a slot the action keys, and create_group onto one.
#   D. local_actions_are_accepted: made local, clear_solver and delete_group
#      remove the keys.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True
PLATFORMS = ("linux", "win32")
BACKENDS = ("real",)

_CHECKS = (
    "A_clear_refuses_linked_pin_keys",
    "B_clear_refuses_linked_scene_keys",
    "C_group_slots_refuse_linked_keys",
    "D_local_actions_are_accepted",
)

_BODY = r"""
import os
import tempfile
import traceback

dh = DriverHelpers(pkg, result)
FOLDER = tempfile.mkdtemp()


def build(name):
    mesh = bpy.data.meshes.new(name + "Data")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    mesh.from_pydata(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    mesh.update()
    return obj


def curves(owner):
    ad = owner.animation_data
    action = ad.action if ad is not None else None
    if action is None:
        return []
    return sorted(
        (fc.data_path, fc.array_index, [tuple(p.co) for p in fc.keyframe_points])
        for layer in action.layers for strip in layer.strips
        for bag in strip.channelbags for fc in bag.fcurves)


def link(owner, name):
    local = owner.animation_data.action
    local.name = name
    path = os.path.join(FOLDER, name + ".blend")
    bpy.data.libraries.write(path, {local}, fake_user=True)
    owner.animation_data.action = None
    bpy.data.actions.remove(local)
    with bpy.data.libraries.load(path, link=True) as (src, dst):
        dst.actions = [name]
    linked = dst.actions[0]
    owner.animation_data.action = linked
    owner.animation_data.action_slot = linked.slots[0]
    if linked.is_editable or not curves(owner):
        raise RuntimeError("premise: %s is not a linked keyed action" % name)
    return linked


try:
    for existing in list(bpy.data.objects):
        bpy.data.objects.remove(existing, do_unlink=True)
    sheet = build("Sheet")
    scene = bpy.context.scene
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    solver = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    ids = [1]

    def call(name, arguments=None):
        ids[0] += 1
        payload, raw = mcp_tool(
            pkg, url, name, arguments or {}, request_id=ids[0])
        return {"isError": bool(raw.get("isError")),
                "message": str(payload.get("message", ""))}, payload

    def must(name, arguments=None):
        reply, payload = call(name, arguments)
        if reply["isError"]:
            raise RuntimeError("%s: %r" % (name, payload))
        return payload

    def groups():
        return must("get_active_groups")

    def group_ids():
        return sorted(g.uuid for g in iterate_groups())

    def iterate_groups():
        module = __import__(pkg + ".models.groups", fromlist=["_"])
        return list(module.iterate_active_object_groups(bpy.context.scene))

    def state_of():
        return (group_ids(), curves(scene), curves(sheet.data),
                [len(g.assigned_objects) for g in iterate_groups()])

    group = must("create_group", {"name": "Cloth", "type": "SHELL"})["group_uuid"]
    must("add_objects_to_group", {"group_uuid": group, "object_names": ["Sheet"]})
    must("create_vertex_group",
         {"object_name": "Sheet", "name": "Pin", "indices": [0, 1]})
    pin = {"group_uuid": group, "vertex_group_identifier": "Sheet::Pin"}
    must("add_pin_vertex_group", pin)
    scene.frame_set(5)
    must("add_pin_keyframe", pin)
    must("set_group_material_keyframe",
         {"group_uuid": group, "property_name": "friction", "frame": 5,
          "value": 0.25})
    must("set_scene_keyframe",
         {"setting": "gravity", "frame": 5, "vector": [0.0, 0.0, -1.0]})

    def refused_by_clear():
        before = state_of()
        tool, _ = call("clear_solver")
        try:
            solver.clear()
            api = ""
        except RuntimeError as exc:
            api = str(exc)
        return (tool["isError"] and "linked from another" in tool["message"]
                and "linked from another" in api and state_of() == before,
                {"tool": tool, "api": api, "before": before,
                 "after": state_of()})

    mesh_action = link(sheet.data, "PinTrack")
    dh.record("A_clear_refuses_linked_pin_keys", *refused_by_clear())
    mesh_action.make_local()

    scene_action = link(scene, "SceneTrack")
    dh.record("B_clear_refuses_linked_scene_keys", *refused_by_clear())

    rows = {}
    before = state_of()
    for name, arguments in (("delete_group", {"group_uuid": group}),
                            ("delete_all_groups", {})):
        reply, _ = call(name, arguments)
        rows[name] = dict(reply, unchanged=state_of() == before)
    # The action keys a slot no group is in: the next group made takes it.
    path = next(fc[0] for fc in curves(scene) if "object_group_" in fc[0])
    stem = path.split(".friction")[0]
    scene_action.make_local()
    bag = scene.animation_data.action.layers[0].strips[0].channelbag(
        scene.animation_data.action_slot)
    spare = stem.rsplit("_", 1)[0] + "_1.friction"
    bag.fcurves.new(spare).keyframe_points.insert(5, 0.75)
    link(scene, "SpareTrack")
    before = state_of()
    for name, arguments in (("duplicate_group", {"group_uuid": group}),
                            ("create_group", {"type": "SHELL"})):
        reply, _ = call(name, arguments)
        rows[name] = dict(reply, unchanged=state_of() == before)
    dh.record(
        "C_group_slots_refuse_linked_keys",
        all(row["isError"] and "linked from another" in row["message"]
            and row["unchanged"] for row in rows.values()),
        rows)

    scene.animation_data.action.make_local()
    cleared, _ = call("clear_solver")
    mesh_left = curves(sheet.data)
    scene_left = [fc[0] for fc in curves(scene)
                  if "gravity" in fc[0] or stem in fc[0]]
    again = must("create_group", {"type": "SHELL"})["group_uuid"]
    must("set_group_material_keyframe",
         {"group_uuid": again, "property_name": "friction", "frame": 7,
          "value": 0.5})
    deleted, _ = call("delete_group", {"group_uuid": again})
    left = [fc[0] for fc in curves(scene) if stem in fc[0]]
    dh.record(
        "D_local_actions_are_accepted",
        not cleared["isError"] and mesh_left == [] and scene_left == []
        and not deleted["isError"] and left == [],
        {"cleared": cleared, "mesh": mesh_left, "scene": scene_left,
         "deleted": deleted, "left": left})
    mcp_mod.stop_mcp_server()
except Exception:
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + ml.MCP_LIB + _BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in _CHECKS:
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
