# File: scenarios/bl_mcp_pin_keys_refuse_linked_action.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# add_pin_keyframe and delete_pin_keyframes on a mesh whose action is linked
# from another .blend. Blender skips a key inserted there and takes a removal
# that the next load undoes, so both tools refuse and change nothing: without
# the refusal the key call marked the pin keyframed with no key written, and
# the delete call reported success for curves that come back on reload.
#
#   A. ``key_is_refused_on_a_linked_action`` -- refused at a new frame and at a
#      frame the linked action already keys; no marker, no curve changes.
#   B. ``delete_is_refused_on_a_linked_action`` -- the pin keeps its keys and
#      its marker.
#   C. ``local_action_is_accepted`` -- made local, both calls work.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True
PLATFORMS = ("linux", "win32")
BACKENDS = ("real",)


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

import os
import tempfile

VG = "PinRow"
PIN = [0, 1, 2]


def build(name):
    mesh = bpy.data.meshes.new(name + "Data")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    mesh.from_pydata(
        [(c * 0.5, row * 0.5, 0.0) for row in range(3) for c in range(3)], [],
        [(row * 3 + c, row * 3 + c + 1, row * 3 + c + 4, row * 3 + c + 3)
         for row in range(2) for c in range(2)])
    mesh.update()
    return obj


def curves(obj):
    ad = obj.data.animation_data
    action = ad.action if ad is not None else None
    found = []
    if action is None:
        return found
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for fc in bag.fcurves:
                    found.append((fc.data_path, fc.array_index,
                                  [(p.co[0], p.co[1], p.interpolation)
                                   for p in fc.keyframe_points]))
    return sorted(found)


try:
    for existing in list(bpy.data.objects):
        bpy.data.objects.remove(existing, do_unlink=True)
    keyed_obj = build("Keyed")
    fresh_obj = build("Fresh")
    scene = bpy.context.scene

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    request_id = {"next": 1}

    def call(name, arguments):
        request_id["next"] += 1
        return mcp_tool(pkg, url, name, arguments, request_id=request_id["next"])

    def must(name, arguments):
        payload, _raw = call(name, arguments)
        if payload.get("status") != "success":
            raise RuntimeError("%s: %r" % (name, payload))
        return payload

    group_uuid = must("create_group", {"name": "G", "type": "SHELL"})["group_uuid"]
    must("add_objects_to_group",
         {"group_uuid": group_uuid, "object_names": ["Keyed", "Fresh"]})
    for name in ("Keyed", "Fresh"):
        must("create_vertex_group", {"object_name": name, "name": VG, "indices": PIN})
        must("add_pin_vertex_group",
             {"group_uuid": group_uuid, "vertex_group_identifier": name + "::" + VG})

    def pin_args(name):
        return {"group_uuid": group_uuid, "vertex_group_identifier": name + "::" + VG}

    def ops(name):
        return [o.get("op_type") for o in
                must("list_pin_operations", pin_args(name)).get("operations") or []]

    scene.frame_set(5)
    must("add_pin_keyframe", pin_args("Keyed"))

    # The keyed action goes to a library and comes back linked, on both meshes.
    library = os.path.join(tempfile.mkdtemp(), "actions.blend")
    local = keyed_obj.data.animation_data.action
    local.name = "PinTrack"
    bpy.data.libraries.write(library, {local}, fake_user=True)
    keyed_obj.data.animation_data.action = None
    bpy.data.actions.remove(local)
    with bpy.data.libraries.load(library, link=True) as (src, dst):
        dst.actions = ["PinTrack"]
    linked = dst.actions[0]
    for obj in (keyed_obj, fresh_obj):
        anim = obj.data.animation_data or obj.data.animation_data_create()
        anim.action = linked
        anim.action_slot = linked.slots[0]
    before = curves(keyed_obj)
    if linked.is_editable or not before:
        raise RuntimeError("premise: linked=%r curves=%r" % (linked, before))

    attempts = {}
    for label, name, frame in (("new_frame", "Fresh", 9), ("held_frame", "Fresh", 5),
                               ("rekey", "Keyed", 5)):
        scene.frame_set(frame)
        payload, raw = call("add_pin_keyframe", pin_args(name))
        attempts[label] = {"isError": raw.get("isError"),
                           "message": payload.get("message"), "ops": ops(name)}
    mcp_check(
        result, "A_key_is_refused_on_a_linked_action",
        all(a["isError"] is True and "linked from another" in a["message"]
            for a in attempts.values())
        and attempts["new_frame"]["ops"] == []
        and attempts["held_frame"]["ops"] == []
        and curves(keyed_obj) == before,
        {"attempts": attempts, "before": before, "after": curves(keyed_obj)},
    )

    payload, raw = call("delete_pin_keyframes", pin_args("Keyed"))
    mcp_check(
        result, "B_delete_is_refused_on_a_linked_action",
        raw.get("isError") is True
        and "linked from another" in payload.get("message", "")
        and ops("Keyed") == ["EMBEDDED_MOVE"]
        and curves(keyed_obj) == before,
        {"payload": payload, "ops": ops("Keyed"), "after": curves(keyed_obj)},
    )

    linked.make_local()
    scene.frame_set(9)
    keyed, _raw = call("add_pin_keyframe", pin_args("Keyed"))
    deleted, _raw = call("delete_pin_keyframes", pin_args("Keyed"))
    mcp_check(
        result, "C_local_action_is_accepted",
        keyed.get("status") == "success"
        and keyed.get("keyframed_frames") == [5, 9]
        and deleted.get("status") == "success"
        and deleted.get("removed_frames") == [5, 9]
        and ops("Keyed") == [],
        {"keyed": keyed, "deleted": deleted},
    )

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
