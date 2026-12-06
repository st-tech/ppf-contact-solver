# File: scenarios/bl_padlock_wins_over_profile.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A padlock wins over a material profile and over a type switch, as it already
# does over a preset and a paste: every tool that writes a group's material
# values at once leaves a locked value as it is.
#
# Background: switching a group's Type to Rod wrote its rod contact gap,
# contact offset and bend over locked values, and loading a material profile
# (the panel's dropdown, its Reload button, MCP load_profile) wrote every value
# the profile names, locked or not.
#
#   A. type_switch_keeps_locked: a Shell group with contact_gap,
#      contact_offset and bend locked is switched to Rod and keeps all three,
#      while an unlocked group switched the same way takes the rod values, so
#      the skip is the lock and not a switch that writes nothing.
#   B. profile_dropdown_keeps_locked: picking a material profile (saved from
#      a Rod group, so it also switches the Type) keeps the locked values and
#      writes an unlocked one.
#   C. profile_reload_keeps_locked: the Reload button re-applies the profile
#      with the same rule.
#   D. mcp_load_profile_keeps_locked: MCP load_profile succeeds, keeps the
#      locked values, names them under 'kept_locked', and writes the rest.
#   E. first_strand_keeps_locked_offset: the first Hair Curves object added
#      to a Rod group zeroes the contact offset, except a locked one; the
#      unlocked ratio beside it is still zeroed.
#   F. paste_counts_only_clipboard_locks: the panel's Paste reports as kept
#      only the locks the clipboard would have written, the count MCP
#      paste_material_parameters gives, not every closed padlock.
#   G. core_profile_apply_keeps_locked: core.profile.apply_material_profile
#      itself keeps locked values, so no caller of it can bypass the rule.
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

LOCKED = {"contact_gap": 0.0073, "contact_offset": 0.0234, "bend": 55.0}


def close(a, b):
    return abs(a - b) < 1e-6 * max(1.0, abs(b))


def locked_kept(group):
    return {k: getattr(group, k) for k in LOCKED}, all(
        close(getattr(group, k), v) for k, v in LOCKED.items())


def lock_all(group):
    group.use_group_bounding_box_diagonal = False
    for key, value in LOCKED.items():
        setattr(group, key, value)
        setattr(group, "lock_" + key, True)


try:
    dh = DriverHelpers(pkg, result)
    dh.reset_scene_to_pinned_plane(name="PadlockMesh")
    root = dh.configure_state(project_name="padlock_profile", frame_count=4)
    dh.api.solver.create_group("Locked", "SHELL")
    dh.api.solver.create_group("Free", "SHELL")
    dh.api.solver.create_group("Donor", "ROD")
    group, free, donor = root.object_group_0, root.object_group_1, root.object_group_2

    # A. Type switch.
    lock_all(group)
    group.object_type = "ROD"
    values, kept = locked_kept(group)
    free.object_type = "ROD"
    free_vals = {k: getattr(free, k) for k in LOCKED}
    dh.record(
        "A_type_switch_keeps_locked",
        kept and close(free.contact_gap, 0.001)
        and close(free.contact_offset, 0.005) and close(free.bend, 1.0),
        {"locked_group": values, "expected": LOCKED, "unlocked_group": free_vals},
    )

    # B. Profile dropdown. The profile is saved from a Rod group whose values
    # all differ from the locked ones, plus a friction the target lacks.
    profile_mod = __import__(pkg + ".core.profile",
                             fromlist=["read_material_profile", "save_profile_entry"])
    group.object_type = "SHELL"
    lock_all(group)
    group.friction = 0.11
    donor.use_group_bounding_box_diagonal = False
    donor.contact_gap = 0.0031
    donor.contact_offset = 0.0042
    donor.bend = 7.0
    donor.friction = 0.77
    path = os.path.join(tempfile.mkdtemp(prefix="padlock_profile_"), "mat.toml")
    profile_mod.save_profile_entry(path, "RodDonor",
                                   profile_mod.read_material_profile(donor))
    group.material_profile_path = path
    group.material_profile_selection = "RodDonor"
    values, kept = locked_kept(group)
    dh.record(
        "B_profile_dropdown_keeps_locked",
        kept and group.object_type == "ROD" and close(group.friction, 0.77),
        {"locked": values, "expected": LOCKED, "type": group.object_type,
         "friction": group.friction},
    )

    # C. Reload button.
    group.friction = 0.22
    ret = bpy.ops.object.reload_material_profile(group_index=0)
    values, kept = locked_kept(group)
    dh.record(
        "C_profile_reload_keeps_locked",
        ret == {"FINISHED"} and kept and close(group.friction, 0.77),
        {"ret": sorted(ret), "locked": values, "friction": group.friction},
    )

    # D. MCP load_profile, called in process.
    presets = __import__(pkg + ".mcp.handlers.presets", fromlist=["load_profile"])
    group.friction = 0.33
    answer = presets.load_profile({
        "kind": "MATERIAL", "name": "RodDonor",
        "group_uuid": group.uuid, "path": path,
    })
    values, kept = locked_kept(group)
    dh.record(
        "D_mcp_load_profile_keeps_locked",
        answer.get("status") == "success" and kept
        and close(group.friction, 0.77)
        and sorted(answer.get("kept_locked") or []) == sorted(LOCKED),
        {"answer": answer, "locked": values, "friction": group.friction},
    )
    # E. First strand. A fresh Rod group with its offset locked and its
    # ratio not.
    dh.api.solver.create_group("Hair", "ROD")
    hair_group = root.object_group_3
    hair_group.use_group_bounding_box_diagonal = False
    hair_group.contact_offset = 0.0234
    hair_group.lock_contact_offset = True
    hair_group.contact_offset_rat = 0.5
    curves = bpy.data.hair_curves.new("PadlockHair")
    curves.add_curves([3])
    curves.attributes["position"].data.foreach_set(
        "vector", [0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.02, 0.0, 0.0])
    hair = bpy.data.objects.new("PadlockHair", curves)
    bpy.context.collection.objects.link(hair)
    bpy.ops.object.select_all(action="DESELECT")
    hair.select_set(True)
    bpy.context.view_layer.objects.active = hair
    ret = bpy.ops.object.add_objects_to_group(group_index=3)
    dh.record(
        "E_first_strand_keeps_locked_offset",
        ret == {"FINISHED"} and len(hair_group.assigned_objects) == 1
        and close(hair_group.contact_offset, 0.0234)
        and hair_group.contact_offset_rat == 0.0,
        {"ret": sorted(ret), "assigned": len(hair_group.assigned_objects),
         "contact_offset": hair_group.contact_offset,
         "contact_offset_rat": hair_group.contact_offset_rat},
    )

    # F. Paste message. A Shell target locks one shell parameter and one
    # solid parameter; a paste from a Shell source carries only the first.
    profile_ops = __import__(pkg + ".ui.dynamics.profile_ops",
                             fromlist=["OBJECT_OT_PasteMaterialParams"])
    free.object_type = "SHELL"
    group.object_type = "SHELL"
    for prop in ("shell_density", "solid_density"):
        setattr(group, "lock_" + prop, True)
    bpy.ops.object.copy_material_params(group_index=1)

    class _Op:
        group_index = 0

        def __init__(self):
            self.reports = []

        def report(self, kind, message):
            self.reports.append(message)

    op = _Op()
    ret = profile_ops.OBJECT_OT_PasteMaterialParams.execute(op, bpy.context)
    mcp_kept = presets.paste_material_parameters(
        {"group_uuid": group.uuid}).get("kept_locked")
    want = "Material params pasted; %d locked value(s) kept" % len(mcp_kept or [])
    dh.record(
        "F_paste_counts_only_clipboard_locks",
        ret == {"FINISHED"} and op.reports == [want]
        and "shell_density" in (mcp_kept or [])
        and "solid_density" not in (mcp_kept or []),
        {"reports": op.reports, "want": want, "mcp_kept": mcp_kept},
    )
    # G. The core apply, called directly.
    group.object_type = "SHELL"
    lock_all(group)
    group.friction = 0.44
    profile_mod.apply_material_profile(
        profile_mod.read_material_profile(donor), group)
    values, kept = locked_kept(group)
    dh.record(
        "G_core_profile_apply_keeps_locked",
        kept and close(group.friction, 0.77) and group.object_type == "ROD",
        {"locked": values, "friction": group.friction,
         "type": group.object_type},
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
