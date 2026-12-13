# File: scenarios/bl_mcp_float_decimals.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A float property is a C float, and the reply must show the decimal the user
# wrote, not the double the float widens to.
#
# Assertions:
#   A. ``updates_show_what_was_written`` -- set_group_material_properties
#      answers "friction: 0.5 -> 0.3", not "-> 0.30000001192092896".
#   B. ``range_refusal_names_the_registered_limits`` -- a value past a limit
#      is refused with "0.001 to 0.01", not 0.0010000000474974513.
#   D. ``a_float_written_again_is_no_change`` -- a padlocked or keyframed
#      parameter holding 0.3 takes 0.3 again (its C float is the same value),
#      and refuses 0.4.
#   E. ``every_reader_shows_what_was_written`` -- the list tools (a material
#      map's target, a velocity keyframe's speed, an invisible sphere's
#      radius) and the map target's range refusal give decimals too, since
#      every reply is read through the same rule.
#   F. ``a_profile_file_holds_what_was_written`` -- a saved profile reads
#      "step_size = 0.002", not 0.0020000000949949026, and loads back to the
#      same stored value.
#   C. ``reads_show_what_was_written`` -- get_group_material_properties reports
#      the stored value, default, min and max as decimals, and
#      get_scene_parameters reports the gravity written as 9.8.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)
NEEDS_BLENDER = True
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [800]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=2, size=2)
    bpy.context.object.name = "Cloth"
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")

    shell = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": shell, "object_names": ["Cloth"]})

    # ----- A --------------------------------------------------------
    set_a = call("set_group_material_properties", {
        "group_uuid": shell,
        "properties": {"friction": 0.3, "contact_gap": 0.002, "bend": 2.2}})
    updates = set_a.get("updates", [])
    mcp_check(result, "A_updates_show_what_was_written",
              set_a.get("status") == "success"
              and "friction: 0.5 -> 0.3" in updates
              and any(u.startswith("contact_gap: 0.001 -> 0.002") for u in updates)
              and "bend: 10.0 -> 2.2" in updates,
              {"reply": set_a})

    # ----- B --------------------------------------------------------
    low = call("set_group_material_properties", {
        "group_uuid": shell, "properties": {"contact_gap": 0.0003}})
    message = low.get("message", "")
    mcp_check(result, "B_range_refusal_names_the_registered_limits",
              low.get("status") == "error" and "0.001 to 0.01," in message,
              {"reply": low})

    # ----- C --------------------------------------------------------
    report = call("get_group_material_properties", {"group_uuid": shell})
    if "properties" not in report:
        raise RuntimeError("report: %r" % (report,))
    friction = report["properties"]["friction"]
    gap = report["properties"]["contact_gap"]
    call("set_scene_parameters", {"gravity": [0.0, 0.0, -9.8]})
    scene_params = call("get_scene_parameters")
    mcp_check(result, "C_reads_show_what_was_written",
              friction["value"] == 0.3 and friction["default"] == 0.5
              and gap["value"] == 0.002 and gap["default"] == 0.001
              and gap["min"] == 0.001 and gap["max"] == 0.01
              and scene_params["parameters"]["gravity"] == [0.0, 0.0, -9.8],
              {"friction": friction, "gap": gap,
               "gravity": scene_params.get("parameters", {}).get("gravity")})

    # ----- D --------------------------------------------------------
    call("set_group_material_locks", {"group_uuid": shell, "locks": {"friction": True}})
    same = call("set_group_material_properties", {
        "group_uuid": shell, "properties": {"friction": 0.3}})
    other = call("set_group_material_properties", {
        "group_uuid": shell, "properties": {"friction": 0.4}})
    call("set_group_material_locks", {"group_uuid": shell, "locks": {"friction": False}})
    call("set_group_material_keyframe", {
        "group_uuid": shell, "property_name": "friction", "frame": 1, "value": 0.3})
    same_keyed = call("set_group_material_properties", {
        "group_uuid": shell, "properties": {"friction": 0.3}})
    other_keyed = call("set_group_material_properties", {
        "group_uuid": shell, "properties": {"friction": 0.4}})
    mcp_check(result, "D_a_float_written_again_is_no_change",
              same.get("status") == "success" and other.get("status") == "error"
              and same_keyed.get("status") == "success"
              and other_keyed.get("status") == "error",
              {"same": same, "other": other, "same_keyed": same_keyed,
               "other_keyed": other_keyed})

    # ----- E --------------------------------------------------------
    vg = bpy.data.objects["Cloth"].vertex_groups.new(name="W")
    vg.add([0, 1], 0.7, "REPLACE")
    call("add_material_map", {
        "group_uuid": shell, "parameter": "friction", "source_type": "VERTEX_GROUP",
        "source_name": "W", "target_value": 0.3})
    maps = call("list_material_maps", {"group_uuid": shell})
    low_map = call("add_material_map", {
        "group_uuid": shell, "parameter": "young-mod", "source_type": "VERTEX_GROUP",
        "source_name": "W", "target_value": 0.0099})
    call("add_velocity_keyframe", {
        "group_uuid": shell, "object_name": "Cloth", "frame": 5,
        "direction": [1.0, 0.0, 0.0], "speed": 0.7})
    kfs = call("list_velocity_keyframes", {
        "group_uuid": shell, "object_name": "Cloth"})
    call("add_invisible_sphere", {"position": [0.0, 0.0, 0.0], "radius": 0.7})
    spheres = call("list_invisible_colliders")
    mcp_check(result, "E_every_reader_shows_what_was_written",
              maps["maps"][0]["target_value"] == 0.3
              and low_map.get("status") == "error"
              and "below the 0.01 minimum" in low_map.get("message", "")
              and kfs["keyframes"][0]["speed"] == 0.7
              and spheres["colliders"][0]["radius"] == 0.7,
              {"maps": maps, "low_map": low_map, "kfs": kfs, "spheres": spheres})

    # ----- F --------------------------------------------------------
    import os
    import re
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "scene.toml")
        call("set_scene_parameters", {"step_size": 0.004, "air_density": 0.003})
        saved = call("save_profile", {"kind": "SCENE", "name": "F", "path": path})
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        call("set_scene_parameters", {"step_size": 0.006, "air_density": 0.001})
        loaded = call("load_profile", {"kind": "SCENE", "name": "F", "path": path})
        state = __import__(pkg + ".models.groups", fromlist=["get_addon_data"]) \
            .get_addon_data(bpy.context.scene).state
        import struct
        image = lambda v: struct.unpack("f", struct.pack("f", v))[0]
        mcp_check(result, "F_a_profile_file_holds_what_was_written",
                  saved.get("status") == "success" and loaded.get("status") == "success"
                  and "step_size = 0.004\n" in text and "air_density = 0.003\n" in text
                  and not re.search(r"\d\.\d{10,}", text)
                  and state.step_size == image(0.004) and state.air_density == image(0.003),
                  {"text": text[:400], "saved": saved, "loaded": loaded})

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
