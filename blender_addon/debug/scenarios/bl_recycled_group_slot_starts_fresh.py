# File: scenarios/bl_recycled_group_slot_starts_fresh.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A group made in the slot a deleted group left starts as a fresh group.
#
# Background: Create Group takes the lowest free slot and resets it, but the
# reset left the material and pin profile paths, Preview Direction and the
# collision windows toggle as the deleted group had them. The new group then
# showed the old group's profile file and entry, and Reload (or Save, which
# skips its file browser when an entry is selected) worked on that file.
#
#   A. recycled_slot_matches_fresh: every setting of a group made in a slot
#      whose previous group had all its settings changed and was deleted
#      reads as a group made in an unused slot (uuid aside).
#   B. reload_ignores_deleted_groups_profile: Reload Material Profile on that
#      group is cancelled and leaves its friction at the default, instead of
#      loading the deleted group's profile entry.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(m):
    return __import__(pkg + m, fromlist=["x"])


try:
    groups = imp(".models.groups")
    scene = bpy.context.scene
    root = groups.get_addon_data(scene)

    def settings(g):
        out = {}
        for p in g.bl_rna.properties:
            if p.identifier in ("rna_type", "uuid") or p.type == "POINTER":
                continue
            v = getattr(g, p.identifier)
            if p.type == "COLLECTION":
                out[p.identifier] = len(v)
            elif p.type in ("INT", "FLOAT", "BOOLEAN") and getattr(p, "is_array", False):
                out[p.identifier] = [round(x, 6) if isinstance(x, float) else x for x in v]
            elif isinstance(v, float):
                out[p.identifier] = round(v, 6)
            else:
                out[p.identifier] = v
        return out

    def create():
        slot = groups.find_available_group_slot(scene)
        bpy.ops.object.create_group()
        return slot, getattr(root, "object_group_" + str(slot))

    # A fresh group, as an unused slot gives it.
    slot_a, g = create()
    fresh = settings(g)

    # Change every plain setting, the way a user working on the group would.
    for p in g.bl_rna.properties:
        if p.is_readonly or p.type in ("COLLECTION", "POINTER"):
            continue
        if p.identifier in ("active", "uuid", "name"):
            continue
        try:
            cur = getattr(g, p.identifier)
            if p.type == "STRING":
                setattr(g, p.identifier, "changed")
            elif p.type == "BOOLEAN" and not p.is_array:
                setattr(g, p.identifier, not cur)
            elif p.type == "ENUM" and not p.is_enum_flag:
                others = [i.identifier for i in p.enum_items if i.identifier != cur]
                if others:
                    setattr(g, p.identifier, others[-1])
            elif p.type in ("INT", "FLOAT") and not p.is_array:
                step = 1 if p.type == "INT" else 0.5
                setattr(g, p.identifier,
                        cur + step if cur + step <= p.hard_max else cur - step)
        except Exception:
            pass

    # Give it a material profile with one entry and keep it selected.
    profile_dir = tempfile.mkdtemp(prefix="ppf_recycled_slot_")
    profile_path = os.path.join(profile_dir, "material_profile.toml")
    g.friction = 0.125
    bpy.ops.object.save_material_profile(
        filepath=profile_path, entry_name="Soft", group_index=slot_a)
    with open(profile_path, "rb") as f:
        saved_bytes = f.read()

    bpy.ops.object.delete_group(group_index=slot_a)
    slot_b, g2 = create()
    again = settings(g2)
    diff = {k: [fresh[k], again.get(k)] for k in fresh if fresh[k] != again.get(k)}
    result["checks"]["A_recycled_slot_matches_fresh"] = {
        "ok": slot_b == slot_a and not diff,
        "details": {"slot_a": slot_a, "slot_b": slot_b, "diff": diff},
    }

    default_friction = round(g2.friction, 6)
    try:
        reloaded = sorted(bpy.ops.object.reload_material_profile(group_index=slot_b))
    except RuntimeError as exc:
        reloaded = ["RuntimeError: " + str(exc)]
    with open(profile_path, "rb") as f:
        file_kept = f.read() == saved_bytes
    result["checks"]["B_reload_ignores_deleted_groups_profile"] = {
        "ok": reloaded == ["CANCELLED"]
        and round(g2.friction, 6) == default_friction
        and default_friction != 0.125
        and file_kept,
        "details": {"reloaded": reloaded, "friction": g2.friction,
                    "default_friction": default_friction,
                    "path": g2.material_profile_path, "file_kept": file_kept},
    }
    bpy.ops.object.delete_all_groups()
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
