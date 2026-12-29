# File: scenarios/bl_profile_carries_every_parameter.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A saved material or scene profile, and the Duplicate Group button, carry
# every parameter the group or the scene holds, not the subset that was
# whitelisted when the profile was first written.
#
# Background: core.profile kept a hand-written list of the parameters a
# profile holds, and every parameter added afterwards (the PDRD density and
# restitution, the Sand friction and particle mass, both damping rows, the
# directional bend rows, Force Field Weight, a Rod's Shrink, the four Allow
# Intersections checkboxes; Friction Mode, Keep Saved States, Save State on
# Finish, Post Snap Exactly) was left out. A saved entry loaded with the
# target's own values for them, and Duplicate Group made a group that solved
# differently from its source.
#
# The parameters are found AT RUN TIME from the group's RNA, minus the clipboard's
# own exclusion list, so a parameter added later is held to the same rule.
#
#   A. every_material_parameter_is_in_the_profile -- each parameter the
#      material clipboard copies is a field of a material profile, except
#      the Sand grain radius and the selected row of the material maps.
#   B. material_profile_round_trips -- every such parameter, set to a value
#      other than its default on a source group, is stored by MCP
#      save_profile and written onto a second group by MCP load_profile.
#   C. duplicate_group_copies_every_parameter -- the Duplicate button's new
#      group holds the same values.
#   D. scene_profile_round_trips -- Friction Mode, Keep Saved States, Save
#      State on Finish and Post Snap Exactly are stored and loaded back, and
#      World Scaling, Take Unit Scale from Scene and fix_xz are not.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os, tempfile, traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

NOT_IN_A_PROFILE = {"sand_grain_radius", "material_maps_index"}
SCENE_LEFT_OUT = {"world_scaling", "use_scene_unit_scale", "fix_xz"}


def other_value(prop, current):
    if prop.type == "BOOLEAN":
        return not current
    if prop.type == "ENUM":
        for item in prop.enum_items:
            if item.identifier != current:
                return item.identifier
        return current
    if prop.identifier == "fluid_sim":
        return "Air"
    lo, hi = prop.hard_min, prop.hard_max
    if prop.type == "INT":
        for cand in (current + 1, current - 1):
            if lo <= cand <= hi:
                return cand
        return current
    cand = min(max(current * 1.5 + 0.0123, lo), min(hi, 1.0e6))
    if abs(cand - current) < 1e-6:
        cand = max(lo, min(hi, current * 0.5))
    return cand


try:
    dh = DriverHelpers(pkg, result)
    dh.reset_scene_to_pinned_plane(name="ProfileMesh")
    root = dh.configure_state(project_name="profile_every", frame_count=4)
    dh.api.solver.add_fluid_sim("Air")
    dh.api.solver.create_group("Src", "SHELL")
    dh.api.solver.create_group("Dst", "SOLID")
    src, dst = root.object_group_0, root.object_group_1
    profile_mod = __import__(pkg + ".core.profile", fromlist=["_MATERIAL_PARAM_FIELDS"])
    pi = __import__(pkg + ".core.param_introspect", fromlist=["list_copyable_params"])
    presets = __import__(pkg + ".mcp.handlers.presets", fromlist=["save_profile"])

    # A. The profile's fields against the group's RNA.
    names = [n for n in pi.list_copyable_params(src, pi.MATERIAL_CLIPBOARD_EXCLUDE)
             if n not in NOT_IN_A_PROFILE]
    fields = set(profile_mod._MATERIAL_PARAM_FIELDS.values())
    missing = sorted(set(names) - fields)
    dh.record("A_every_material_parameter_is_in_the_profile", not missing,
              {"missing": missing, "checked": len(names)})

    # B. Round trip over MCP.
    props = src.bl_rna.properties
    before = {}
    for n in names:
        before[n] = getattr(src, n)
        if getattr(props[n], "array_length", 0):
            before[n] = tuple(before[n])
    wrote = {}
    for n in names:
        p = props[n]
        if getattr(p, "array_length", 0):
            continue
        target = other_value(p, getattr(src, n))
        try:
            setattr(src, n, target)
        except Exception:
            continue
        wrote[n] = getattr(src, n)
    # The panel's own rule decides which of the writes stuck.
    changed = sorted(n for n in wrote if wrote[n] != before[n])
    path = os.path.join(tempfile.mkdtemp(prefix="profile_every_"), "mat.toml")
    saved = presets.save_profile({
        "kind": "MATERIAL", "name": "Everything",
        "group_uuid": src.uuid, "path": path})
    loaded = presets.load_profile({
        "kind": "MATERIAL", "name": "Everything",
        "group_uuid": dst.uuid, "path": path})
    differ = sorted(
        n for n in changed
        if getattr(dst, n) != getattr(src, n)
        and not (props[n].type == "FLOAT"
                 and abs(getattr(dst, n) - getattr(src, n)) < 1e-6))
    dh.record(
        "B_material_profile_round_trips",
        saved.get("status") == "success" and loaded.get("status") == "success"
        and len(changed) > 40 and not differ,
        {"differ": differ, "changed": len(changed),
         "saved": saved.get("status"), "loaded": loaded.get("status"),
         "load_message": loaded.get("message")},
    )

    # C. Duplicate Group.
    ret = bpy.ops.object.duplicate_group(group_index=0)
    dup = root.object_group_2
    differ = sorted(
        n for n in changed
        if getattr(dup, n) != getattr(src, n)
        and not (props[n].type == "FLOAT"
                 and abs(getattr(dup, n) - getattr(src, n)) < 1e-6))
    dh.record("C_duplicate_group_copies_every_parameter",
              ret == {"FINISHED"} and dup.active and not differ,
              {"ret": sorted(ret), "differ": differ})

    # D. Scene profile.
    state = root.state
    state.friction_mode = "MEAN"
    state.keep_states = 3
    state.save_state_on_finish = True
    state.post_snap_exactly = False
    state.world_scaling = 2.5
    state.fix_xz = 0.75
    scene_path = os.path.join(tempfile.mkdtemp(prefix="profile_every_"), "scene.toml")
    saved = presets.save_profile({
        "kind": "SCENE", "name": "Solver", "path": scene_path})
    state.friction_mode = "MIN"
    state.keep_states = 0
    state.save_state_on_finish = False
    state.post_snap_exactly = True
    state.world_scaling = 1.0
    state.fix_xz = 0.0
    loaded = presets.load_profile({
        "kind": "SCENE", "name": "Solver", "path": scene_path})
    keys = set(saved.get("entry_keys") or [])
    dh.record(
        "D_scene_profile_round_trips",
        saved.get("status") == "success" and loaded.get("status") == "success"
        and state.friction_mode == "MEAN" and state.keep_states == 3
        and state.save_state_on_finish is True
        and state.post_snap_exactly is False
        and abs(state.world_scaling - 1.0) < 1e-6 and state.fix_xz == 0.0
        and not (keys & SCENE_LEFT_OUT),
        {"friction_mode": state.friction_mode, "keep_states": state.keep_states,
         "save_state_on_finish": state.save_state_on_finish,
         "post_snap_exactly": state.post_snap_exactly,
         "world_scaling": state.world_scaling, "fix_xz": state.fix_xz,
         "left_out_but_stored": sorted(keys & SCENE_LEFT_OUT)},
    )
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
