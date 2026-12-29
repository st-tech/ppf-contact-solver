# File: scenarios/bl_mcp_bake_single_frame_pose.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Bake Single Frame bakes the solve, whatever else the object carries.
#
# Background: both single-frame bakes read the evaluated object and then
# deleted the cache. A Subdivision Surface below the cache gave more vertices
# than the mesh has, so the bake raised after the cache was gone; a Displace
# there was baked in and applied a second time; a Basis shape key kept showing
# the old pose over the written vertices; and an object disabled in viewports,
# or with its cache switched off, was "baked" to its unsimulated mesh.
#
# No server, no solver: the cache is written through the add-on's own PC2
# writer. Row f of it sits f units up.
#
#   A. subdivision_below_the_cache: both tools bake the row the timeline is
#      on and keep the modifier.
#   B. displace_below_the_cache: the pose is not baked with the Displace in.
#   C. basis_shape_key: the object shows the baked pose.
#   D. disabled_or_switched_off: the pose comes from the solve.
#   E. extra_shape_key_refused: both tools refuse; cache, group and mesh stay.
#   F. before_the_starting_frame: the object's own pose is baked, and an
#      object disabled in viewports there is refused with nothing changed.
#   G. cache_modifier_with_no_file: still baked and evicted, nothing to lose.
#   H. edit_mode: both tools and Bake Animation refuse, and a running bake
#      waits, with the cache and the group left as they were.
#   I. hair_left_behind_is_named: bake_all_single_frame names the Hair Curves
#      objects it leaves on their cache, as the button's warning does.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os, shutil, tempfile
import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

folder = tempfile.mkdtemp(prefix="ppf_bake_pose_")
mcp_mod = None
try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    pc2 = imp(".core.pc2")
    groups = imp(".models.groups")
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "pose.blend"))
    scene = bpy.context.scene

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    def call(name, **arguments):
        payload, raw = mcp_tool(pkg, url, name, arguments)
        return payload, bool(raw.get("isError"))

    def make(name, start=1.0, with_file=True):
        scene.frame_set(1)
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3)
        obj = bpy.context.object
        obj.name = name
        created, _ = call("create_group")
        uuid = created["group_uuid"]
        call("set_group_type", group_uuid=uuid, type="SHELL")
        call("add_objects_to_group", group_uuid=uuid, object_names=[name])
        group = groups.get_active_group_by_uuid(scene, uuid)
        base = np.array([v.co[:] for v in obj.data.vertices], dtype=np.float32)
        path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if with_file:
            pc2.write_pc2(path, [base + np.array([0, 0, f], dtype=np.float32)
                                 for f in range(4)])
        pc2.setup_mesh_cache_modifier(obj, path, frame_start=start)
        return obj, uuid, group, path

    def heights(mesh):
        return sorted({round(v.co.z, 3) for v in mesh.vertices})

    def shown(obj):
        # What the object shows with its own modifiers off the question.
        mods = [(m, m.show_viewport) for m in obj.modifiers]
        for m, _ in mods:
            m.show_viewport = False
        dg = bpy.context.evaluated_depsgraph_get()
        found = heights(obj.evaluated_get(dg).data)
        for m, was in mods:
            m.show_viewport = was
        return found

    def bake(tool, uuid, name):
        if tool == "single":
            return call("bake_group_single_frame", group_uuid=uuid, object_name=name)
        return call("bake_all_single_frame")

    def discard(obj):
        bpy.data.objects.remove(obj)
        call("delete_all_groups")

    def baked_case(label, prepare, frame=3, expect=2.0):
        rows = {}
        for tool in ("single", "all"):
            obj, uuid, group, path = make("%s_%s" % (label, tool))
            scene.frame_set(frame)
            prepare(obj)
            payload, failed = bake(tool, uuid, obj.name)
            rows[tool] = {
                "failed": failed, "reply": payload,
                "mesh": heights(obj.data), "shown": shown(obj),
                "cache_file": os.path.exists(path),
                "assigned": len(group.assigned_objects),
                "modifiers": [m.name for m in obj.modifiers],
            }
            obj.hide_viewport = False
            discard(obj)
        ok = all(
            not row["failed"] and row["mesh"] == [expect]
            and row["shown"] == [expect] and not row["cache_file"]
            and row["assigned"] == 0 for row in rows.values()
        )
        return ok, rows

    def add_modifier(kind):
        def prepare(obj):
            mod = obj.modifiers.new("Below", kind)
            if kind == "DISPLACE":
                mod.strength = 1.0
                mod.mid_level = 0.0
        return prepare

    ok, rows = baked_case("subsurf", add_modifier("SUBSURF"))
    mcp_check(result, "A_subdivision_below_the_cache",
              ok and all("Below" in row["modifiers"] for row in rows.values()), rows)

    ok, rows = baked_case("displace", add_modifier("DISPLACE"))
    mcp_check(result, "B_displace_below_the_cache", ok, rows)

    ok, rows = baked_case(
        "basis", lambda o: o.shape_key_add(name="Basis", from_mix=False))
    mcp_check(result, "C_basis_shape_key", ok, rows)

    def disable(obj):
        obj.hide_viewport = True

    def cache_off(obj):
        obj.modifiers[pc2.MODIFIER_NAME].show_viewport = False

    disabled_ok, disabled = baked_case("disabled", disable)
    off_ok, off = baked_case("off", cache_off)
    mcp_check(result, "D_disabled_or_switched_off", disabled_ok and off_ok,
              {"disabled": disabled, "off": off})

    rows = {}
    for tool in ("single", "all"):
        obj, uuid, group, path = make("extra_%s" % tool)
        obj.shape_key_add(name="Basis", from_mix=False)
        obj.shape_key_add(name="Extra", from_mix=False)
        scene.frame_set(3)
        payload, failed = bake(tool, uuid, obj.name)
        rows[tool] = {
            "failed": failed, "reply": payload, "mesh": heights(obj.data),
            "cache_file": os.path.exists(path),
            "cache_modifier": pc2.MODIFIER_NAME in obj.modifiers,
            "assigned": len(group.assigned_objects), "frame": scene.frame_current,
        }
        discard(obj)
    mcp_check(
        result, "E_extra_shape_key_refused",
        all(row["failed"] and "Extra" in str(row["reply"]) and row["mesh"] == [0.0]
            and row["cache_file"] and row["cache_modifier"]
            and row["assigned"] == 1 and row["frame"] == 3
            for row in rows.values()), rows)

    # Before the Starting Frame (3) the cache is keyed off.
    obj, uuid, group, path = make("lead", start=3.0)
    scene.frame_set(1)
    payload, failed = bake("single", uuid, obj.name)
    lead = {"failed": failed, "reply": payload, "mesh": heights(obj.data),
            "assigned": len(group.assigned_objects)}
    discard(obj)
    obj, uuid, group, path = make("lead_off", start=3.0)
    scene.frame_set(1)
    obj.hide_viewport = True
    payload, failed = bake("single", uuid, obj.name)
    refused = {"failed": failed, "reply": payload, "cache_file": os.path.exists(path),
               "assigned": len(group.assigned_objects)}
    obj.hide_viewport = False
    discard(obj)
    mcp_check(
        result, "F_before_the_starting_frame",
        not lead["failed"] and lead["mesh"] == [0.0] and lead["assigned"] == 0
        and refused["failed"] and "disabled in viewports" in str(refused["reply"])
        and refused["cache_file"] and refused["assigned"] == 1,
        {"lead": lead, "refused": refused})

    obj, uuid, group, path = make("nofile", with_file=False)
    obj.modifiers.new("Below", "SUBSURF")
    payload, failed = bake("single", uuid, obj.name)
    mcp_check(
        result, "G_cache_modifier_with_no_file",
        not failed and len(group.assigned_objects) == 0
        and pc2.MODIFIER_NAME not in obj.modifiers and heights(obj.data) == [0.0],
        {"failed": failed, "reply": payload, "mesh": heights(obj.data)})
    discard(obj)

    bake_ops = imp(".ui.dynamics.bake_ops")
    rows = {}
    for tool in ("single", "all", "animation"):
        obj, uuid, group, path = make("edit_%s" % tool)
        scene.frame_set(3)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        if tool == "animation":
            payload, failed = call("bake_group_animation", group_uuid=uuid, object_name=obj.name)
        else:
            payload, failed = bake(tool, uuid, obj.name)
        rows[tool] = {"failed": failed, "reply": payload,
                      "cache_file": os.path.exists(path),
                      "assigned": len(group.assigned_objects)}
        if tool == "animation":
            job = bake_ops._bake_job
            job["objects"] = [{"obj_uuid": group.assigned_objects[0].uuid, "n_frames": 2}]
            try:
                waits = (bake_ops._tick_job(), job["status"])
            finally:
                bake_ops._reset_job()
        bpy.ops.object.mode_set(mode="OBJECT")
        discard(obj)
    mcp_check(
        result, "H_edit_mode",
        all(row["failed"] and "Edit Mode" in str(row["reply"]) and row["cache_file"]
            and row["assigned"] == 1 for row in rows.values())
        and waits[0] is True and "Edit Mode" in waits[1],
        {"rows": rows, "waits": waits})

    obj, uuid, group, path = make("withhair")
    curves = bpy.data.hair_curves.new("Strands")
    curves.add_curves([3])
    hair = bpy.data.objects.new("Strands", curves)
    scene.collection.objects.link(hair)
    created, _ = call("create_group")
    rod = created["group_uuid"]
    call("set_group_type", group_uuid=rod, type="ROD")
    call("add_objects_to_group", group_uuid=rod, object_names=["Strands"])
    pc2._curve_cache[pc2.object_pc2_key_readonly(hair)] = np.zeros(
        (2, 3, 3), dtype=np.float32)
    payload, failed = call("bake_all_single_frame")
    left = [a.name for a in groups.get_active_group_by_uuid(
        bpy.context.scene, rod).assigned_objects]
    mcp_check(
        result, "I_hair_left_behind_is_named",
        not failed and payload.get("unbaked_hair_curves") == ["Strands"]
        and payload.get("baked_object_count") == 1
        and "Strands" in payload.get("message", "") and left == ["Strands"],
        {"failed": failed, "reply": payload, "left": left})
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
finally:
    if mcp_mod is not None:
        mcp_mod.stop_mcp_server()
    shutil.rmtree(folder, ignore_errors=True)
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
