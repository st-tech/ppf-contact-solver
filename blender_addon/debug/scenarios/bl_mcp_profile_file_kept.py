# File: scenarios/bl_mcp_profile_file_kept.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Saving a profile leaves a file that reads back, and a static op a captured
# deformation replaces says so.
#
# Assertions:
#   A. non_ascii_entry_name_reads_back -- save_profile under a name such as
#      'Büro' keeps the file readable, with every entry it held.
#   B. nested_tables_survive_a_save -- a table inside another entry is still
#      there, with its values, after a save into the file.
#   C. unkeepable_file_is_left_alone -- a file with a top-level key is refused
#      by save_profile and by the panel's Save button, byte for byte unchanged.
#   D. cached_static_op_warns -- add_static_op and list_static_ops warn while
#      the object has a deformation cache, and not before or after.
#   E. capture_names_the_ops_it_replaces -- capture_static_deformation warns
#      when the object has static ops.
#   F. named_file_is_written_on_a_bound_row -- the Save button given a file
#      and an entry writes those, not the entry the row is bound to.
#   G. dialog_of_a_replaced_group_is_refused -- a profile dialog accepted
#      after its group left the slot reads and writes nothing.
#   H. confirm_for_another_group_is_refused -- Delete Group accepted after
#      the slot it was opened on holds another group deletes nothing.
#   I. confirm_for_another_target_is_refused -- Bake Animation, Convert To
#      Solid Particle Mesh and a repair accepted after what they were opened
#      on changed do nothing.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# Drives the add-on's MCP server only and never asks the solver to step.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP to Blender's MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os
import tempfile
import tomllib
import traceback

import numpy

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    actual_port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % actual_port

    request_ids = [0]

    def call(name, arguments=None):
        request_ids[0] += 1
        payload, _raw = mcp_tool(pkg, url, name, arguments or {},
                                 request_id=request_ids[0])
        return payload

    def read(path):
        with open(path, "rb") as f:
            return f.read()

    def parse(path):
        try:
            return tomllib.loads(read(path).decode("utf-8"))
        except Exception as exc:
            return {"_unreadable": str(exc)}

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    cloth = call("create_group", {"name": "Cloth", "type": "SHELL"})["group_uuid"]

    folder = tempfile.mkdtemp(prefix="ppf_profile_")
    path = os.path.join(folder, "material.toml")
    saved = [call("save_profile", {"kind": "MATERIAL", "name": name,
                                   "group_uuid": cloth, "path": path})
             for name in ("Cotton", "Büro", "布", "Silk")]
    held = parse(path)
    mcp_check(result, "A_non_ascii_entry_name_reads_back",
              all(s.get("status") == "success" for s in saved)
              and set(held) == {"Cotton", "Büro", "布", "Silk"},
              {"replies": [s.get("status") for s in saved], "entries": list(held)})

    nested = os.path.join(folder, "nested.toml")
    with open(nested, "w", encoding="utf-8") as f:
        f.write('[Old]\nfriction = 0.25\nextra = { x = 1, y = [2.5, 3.5] }\n'
                '[Old.pins."[A][b]"]\nobject_uuid = "u"\n'
                '[[Old.pins."[A][b]".operations]]\nop_type = "MOVE_BY"\n')
    before = parse(nested)
    reply = call("save_profile", {"kind": "MATERIAL", "name": "New",
                                  "group_uuid": cloth, "path": nested})
    after = parse(nested)
    mcp_check(result, "B_nested_tables_survive_a_save",
              reply.get("status") == "success"
              and after.get("Old") == before["Old"] and "New" in after,
              {"reply": reply.get("message"), "after": after.get("Old", after)})

    keyed = os.path.join(folder, "keyed.toml")
    with open(keyed, "w", encoding="utf-8") as f:
        f.write('version = 2\n[Old]\nfriction = 0.25\n')
    original = read(keyed)
    over_mcp = call("save_profile", {"kind": "MATERIAL", "name": "New",
                                     "group_uuid": cloth, "path": keyed})
    unchanged_mcp = read(keyed) == original
    panel_error = ""
    try:
        bpy.ops.object.save_material_profile(
            "EXEC_DEFAULT", group_index=0, filepath=keyed, entry_name="New")
    except RuntimeError as exc:
        panel_error = str(exc)
    # The group is bound to the last file saved above; unbind it so the
    # button writes the file it is given.
    call("clear_profile_path", {"kind": "MATERIAL", "group_uuid": cloth})
    try:
        bpy.ops.object.save_material_profile(
            "EXEC_DEFAULT", group_index=0, filepath=keyed, entry_name="New")
    except RuntimeError as exc:
        panel_error = str(exc)
    mcp_check(result, "C_unkeepable_file_is_left_alone",
              over_mcp.get("status") == "error" and unchanged_mcp
              and "nothing was written" in panel_error
              and read(keyed) == original,
              {"mcp": over_mcp.get("message"), "panel": panel_error[-300:],
               "unchanged": read(keyed) == original})

    bound = read(keyed)
    named = os.path.join(folder, "named.toml")
    # The row is bound to `path` or `keyed` by now; either way it stays as it is.
    held_before = read(path)
    bpy.ops.object.save_material_profile(
        "EXEC_DEFAULT", group_index=0, filepath=named, entry_name="Denim")
    mcp_check(result, "F_named_file_is_written_on_a_bound_row",
              os.path.exists(named) and set(parse(named)) == {"Denim"}
              and read(keyed) == bound and read(path) == held_before,
              {"named": parse(named)})

    refusals = []
    for operator in (bpy.ops.object.save_material_profile,
                     bpy.ops.object.open_material_profile):
        stale = os.path.join(folder, "stale.toml")
        try:
            operator("EXEC_DEFAULT", group_index=0, filepath=stale,
                     group_uuid="a-group-since-deleted")
            refusals.append("ran")
        except RuntimeError as exc:
            refusals.append(str(exc))
    mcp_check(result, "G_dialog_of_a_replaced_group_is_refused",
              all("deleted or replaced" in text for text in refusals)
              and not os.path.exists(stale),
              {"refusals": [text[-200:] for text in refusals]})

    kept = str(call("get_active_groups"))
    try:
        bpy.ops.object.delete_group("EXEC_DEFAULT", group_index=0,
                                    opened_for="a-group-since-deleted")
        refusal = "ran"
    except RuntimeError as exc:
        refusal = str(exc)
    mcp_check(result, "H_confirm_for_another_group_is_refused",
              "has changed" in refusal and cloth in str(call("get_active_groups"))
              and cloth in kept,
              {"refusal": refusal[-200:]})

    bpy.ops.mesh.primitive_cube_add(size=0.5)
    cube = bpy.context.active_object
    cube.name = "Collider"
    refusals = []
    for operator, extra in ((bpy.ops.object.bake_animation, {"group_index": 0}),
                            (bpy.ops.ppf.convert_to_particle_mesh, {}),
                            (bpy.ops.object.merge_by_distance, {"acknowledge": True})):
        try:
            operator("EXEC_DEFAULT", opened_for="something-else", **extra)
            refusals.append("ran")
        except RuntimeError as exc:
            refusals.append(str(exc))
    mcp_check(result, "I_confirm_for_another_target_is_refused",
              all("has changed" in text for text in refusals)
              and len(cube.data.vertices) == 8 and len(cube.data.polygons) == 6,
              {"refusals": [text[-200:] for text in refusals]})
    static = call("create_group", {"name": "Col", "type": "STATIC"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": static, "object_names": ["Collider"]})
    where = {"group_uuid": static, "object_name": "Collider"}
    first = call("add_static_op", dict(where, op_type="MOVE_BY"))
    pc2 = __import__(pkg + ".core.pc2", fromlist=["write_static_deform_pc2"])
    pc2.write_static_deform_pc2(cube, numpy.zeros((3, 8, 3), dtype="<f4"), pc2.written_capture_record(cube))
    second = call("add_static_op", dict(where, op_type="SPIN"))
    listed = call("list_static_ops", where)
    pc2.remove_static_deform_pc2(cube)
    cleared = call("list_static_ops", where)

    def warned(reply):
        return any("deformation cache" in w for w in reply.get("warnings", []))

    mcp_check(result, "D_cached_static_op_warns",
              first.get("warnings") == [] and warned(second) and warned(listed)
              and cleared.get("warnings") == [],
              {"before": first.get("warnings"), "cached": listed.get("warnings"),
               "cleared": cleared.get("warnings")})

    cube.shape_key_add(name="Basis")
    key = cube.shape_key_add(name="Bulge")
    key.data[0].co.x -= 0.2
    for frame, value in ((1, 0.0), (5, 1.0)):
        key.value = value
        key.keyframe_insert("value", frame=frame)
    capture = call("capture_static_deformation", where)
    call("abort_static_deformation_capture")
    mcp_check(result, "E_capture_names_the_ops_it_replaces",
              capture.get("status") == "success"
              and any("static ops" in w for w in capture.get("warnings", [])),
              {"reply": capture})

    call("clear_solver")
    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
