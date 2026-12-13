# File: scenarios/bl_sand_unoffered_kept_off.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A profile load and a paste never turn on a switch a SAND group is not offered.
#
# Background: Allow Existing Intersections and Allow Rest Proximity are never
# offered on a SAND group and the build refuses a SAND group that carries one
# on. A MATERIAL profile entry or a clipboard from another Type carrying either
# as true wrote it onto the SAND group anyway (the panel's Reload and MCP
# load_profile share apply_material_profile; paste has its own copy), leaving a
# group that cannot be built.
#
#   A. load_keeps_sand_switches_off -- load_profile onto a SAND group whose
#      switches are off leaves both off and names both under 'kept_off'.
#   B. panel_reload_keeps_them_off -- the panel's Reload button does the same.
#   C. paste_keeps_sand_switches_off -- a clipboard copied from a SOLID group
#      holding both on leaves both off on the SAND target, listed under
#      'kept_off' and not under 'pasted'.
#   D. load_and_paste_still_write_on_solid -- the same entry and clipboard
#      turn both on for a SOLID target.
#   E. false_still_written_on_sand -- an entry holding false turns a stuck-on
#      switch of a SAND group off.
#
#   F. integer_one_is_true_for_kept_off -- an entry holding 1 is kept off too.
#   G. type_change_to_sand_keeps_switches_off -- an entry that sets the Type to
#      SAND is judged on the Type the group is left with.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import tempfile
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

SWITCHES = ("allow_existing_intersection", "allow_rest_proximity")

try:
    dh = DriverHelpers(pkg, result)
    dh.reset_scene_to_pinned_plane(name="SandKeptOffMesh")
    root = dh.configure_state(project_name="sand_kept_off", frame_count=4)
    handlers = __import__(pkg + ".mcp.handlers.group", fromlist=["create_group"])
    presets = __import__(pkg + ".mcp.handlers.presets", fromlist=["load_profile"])

    sand = handlers.create_group({"name": "Grains", "type": "SAND"})["group_uuid"]
    solid = handlers.create_group({"name": "Cube", "type": "SOLID"})["group_uuid"]
    sand_g = handlers.get_active_group_by_uuid_helper(sand)
    solid_g = handlers.get_active_group_by_uuid_helper(solid)

    path = os.path.join(tempfile.mkdtemp(), "mat.toml")
    with open(path, "w", encoding="utf-8") as f:
        f.write("[switches_on]\n")
        f.write("allow_existing_intersection = true\n")
        f.write("allow_rest_proximity = true\n")
        f.write("[switches_one]\n")
        f.write("allow_existing_intersection = 1\n")
        f.write("allow_rest_proximity = 1\n")
        f.write("[to_sand]\n")
        f.write('object_type = "SAND"\n')
        f.write("allow_existing_intersection = true\n")
        f.write("allow_rest_proximity = true\n")
        f.write("[switches_off]\n")
        f.write("allow_existing_intersection = false\n")
        f.write("allow_rest_proximity = false\n")

    def held(g):
        return tuple(bool(getattr(g, n)) for n in SWITCHES)

    def load(uuid, name):
        return presets.load_profile(
            {"kind": "MATERIAL", "name": name, "group_uuid": uuid, "path": path})

    before = held(sand_g)
    reply = load(sand, "switches_on")
    dh.record("A_load_keeps_sand_switches_off",
              reply.get("status") == "success" and before == (False, False)
              and held(sand_g) == (False, False)
              and sorted(reply.get("kept_off", [])) == sorted(SWITCHES)
              and not set(SWITCHES) & set(reply.get("applied_keys", [])),
              {"reply": reply, "held": held(sand_g)})

    # The MCP load bound the file and selected the entry; Reload applies it
    # again, as the panel button does.
    for n in SWITCHES:
        setattr(sand_g, n, False)
    import bpy
    slot = handlers.get_group_index_by_uuid(sand)
    op = bpy.ops.object.reload_material_profile(group_index=slot)
    dh.record("B_panel_reload_keeps_them_off",
              "FINISHED" in op and held(sand_g) == (False, False)
              and sand_g.material_profile_selection == "switches_on",
              {"op": sorted(op), "held": held(sand_g),
               "selected": sand_g.material_profile_selection})

    for n in SWITCHES:
        setattr(solid_g, n, True)
    copied = presets.copy_material_parameters({"group_uuid": solid})
    pasted = presets.paste_material_parameters({"group_uuid": sand})
    dh.record("C_paste_keeps_sand_switches_off",
              copied.get("status") == "success"
              and pasted.get("status") == "success"
              and held(sand_g) == (False, False)
              and sorted(pasted.get("kept_off", [])) == sorted(SWITCHES)
              and not set(SWITCHES) & set(pasted.get("pasted", [])),
              {"reply": pasted, "held": held(sand_g)})

    for n in SWITCHES:
        setattr(solid_g, n, False)
    loaded = load(solid, "switches_on")
    on_after_load = held(solid_g)
    for n in SWITCHES:
        setattr(solid_g, n, False)
    for n in SWITCHES:
        setattr(sand_g, n, True)  # stuck on, as from an older file
    pasted2 = None
    # clipboard still holds the SOLID values copied above (both on)
    solid_b = handlers.create_group({"name": "Cube2", "type": "SOLID"})["group_uuid"]
    solid_bg = handlers.get_active_group_by_uuid_helper(solid_b)
    pasted2 = presets.paste_material_parameters({"group_uuid": solid_b})
    dh.record("D_load_and_paste_still_write_on_solid",
              loaded.get("status") == "success" and on_after_load == (True, True)
              and pasted2.get("status") == "success"
              and held(solid_bg) == (True, True),
              {"load": on_after_load, "paste": held(solid_bg)})

    off = load(sand, "switches_off")
    dh.record("E_false_still_written_on_sand",
              off.get("status") == "success" and held(sand_g) == (False, False)
              and not off.get("kept_off"),
              {"reply": off, "held": held(sand_g)})

    # A switch takes 1 as well as true, and a file may hold either.
    for n in SWITCHES:
        setattr(sand_g, n, False)
    one = load(sand, "switches_one")
    dh.record("F_integer_one_is_true_for_kept_off",
              one.get("status") == "success" and held(sand_g) == (False, False)
              and sorted(one.get("kept_off", [])) == sorted(SWITCHES),
              {"reply": one, "held": held(sand_g)})

    # An entry that turns the Type to SAND is judged on the Type it leaves.
    shell = handlers.create_group({"name": "Sheet", "type": "SHELL"})["group_uuid"]
    shell_g = handlers.get_active_group_by_uuid_helper(shell)
    to_sand = load(shell, "to_sand")
    dh.record("G_type_change_to_sand_keeps_switches_off",
              to_sand.get("status") == "success"
              and shell_g.object_type == "SAND" and held(shell_g) == (False, False)
              and sorted(to_sand.get("kept_off", [])) == sorted(SWITCHES),
              {"reply": to_sand, "held": held(shell_g)})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
