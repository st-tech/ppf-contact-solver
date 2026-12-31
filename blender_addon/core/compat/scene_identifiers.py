# File: core/compat/scene_identifiers.py
# License: GPL-3.0-or-later
#
# UUID migration for old .blend files.
# Assigns UUIDs to all name-based references so the UUID system works.
# Triggered manually via the "Run UUID Migration" button in Debug Options.

import json

import bpy  # pyright: ignore

from .. import stitch_cache
from ..uuid_registry import compute_vg_hash, get_or_create_object_uuid
from ...i18n.text import iface_


def _unreadable_stitch(pair, cause) -> str:
    return iface_(
        "Merge pair {object_a} <-> {object_b}: its stored stitch "
        "cannot be read ({cause}); click Re-snap."
    ).format(object_a=pair.object_a, object_b=pair.object_b, cause=cause)


def needs_migration(scene=None) -> str:
    """Check if UUID migration is needed without modifying anything.

    Looks at *scene*, the shown one by default. Returns an error message if
    migration is needed, or empty string if OK.
    """
    scene = scene or bpy.context.scene
    if not scene:
        return ""
    from ...models.groups import (
        iterate_active_object_groups,
        get_addon_data,
    )

    counts = {"groups": 0, "objects": 0, "pins": 0, "pairs": 0}

    for group in iterate_active_object_groups(scene):
        if not group.uuid:
            counts["groups"] += 1
        for assigned in group.assigned_objects:
            if assigned.name and not assigned.uuid:
                counts["objects"] += 1
        for pin_item in group.pin_vertex_groups:
            if pin_item.name and (not pin_item.object_uuid or not pin_item.vg_hash):
                counts["pins"] += 1

    root = get_addon_data(scene)
    if hasattr(root, "state"):
        state = root.state
        for pair in state.merge_pairs:
            if (pair.object_a and not pair.object_a_uuid) or \
               (pair.object_b and not pair.object_b_uuid):
                counts["pairs"] += 1
            elif pair.cross_stitch_json:
                # Through the cache, so the load that asks this leaves the
                # panel and the overlay nothing to parse.
                facts = stitch_cache.stitch_of(
                    stitch_cache.slot_of(scene, pair), pair.cross_stitch_json,
                )
                if facts.error is not None:
                    return _unreadable_stitch(pair, facts.error)
                if not facts.is_object:
                    return _unreadable_stitch(pair, iface_("not an object"))
                if facts.legacy_names:
                    counts["pairs"] += 1

    total = sum(counts.values())
    if total == 0:
        return ""
    parts = [f"{v} {k}" for k, v in counts.items() if v > 0]
    return iface_("UUID migration needed ({parts}). Run UUID Migration first.").format(
        parts=", ".join(parts))


def migrate_legacy_data(scene=None) -> str:
    """Migrate old name-based data to UUID-based, telling a failure as text.

    The Run UUID Migration button shows the text. The load handler and the
    appended-scene timer call ``migrate_scene_identifiers``, which raises, so
    a failure is collected and raised with the others rather than read as a
    summary.
    """
    try:
        return migrate_scene_identifiers(scene)
    except Exception as e:
        return iface_("Migration error: {error}").format(error=e)


def migrate_scene_identifiers(scene=None) -> str:
    """Migrate old name-based data to UUID-based.

    Assigns UUIDs to:
    - AssignedObjects (group membership)
    - PinVertexGroupItems (pin references)
    - MergePairItems (snap/stitch pairs)
    - Cross-stitch JSON embedded in merge pairs

    Migrates *scene*, the shown one by default. Returns a summary string and
    raises what fails.
    """
    scene = scene or bpy.context.scene
    if not scene:
        return ""
    from ...models.groups import (
        iterate_active_object_groups,
        get_addon_data,
        decode_vertex_group_identifier,
    )

    migrated_objects = []
    migrated_pins = []
    migrated_pairs = []
    migrated_groups = []

    for group in iterate_active_object_groups(scene):
        # Group-level UUID (safe to write here — operator context)
        if not group.uuid:
            group.ensure_uuid()
            migrated_groups.append(group.name or "unnamed")

        # Assigned objects
        for assigned in group.assigned_objects:
            if assigned.name and not assigned.uuid:
                obj = bpy.data.objects.get(assigned.name)
                if obj:
                    assigned.uuid = get_or_create_object_uuid(obj)
                    migrated_objects.append(assigned.name)

        # Pin vertex groups
        for pin_item in group.pin_vertex_groups:
            obj_name, vg_name = decode_vertex_group_identifier(pin_item.name) if pin_item.name else (None, None)
            if not obj_name:
                continue
            obj = bpy.data.objects.get(obj_name)
            if not obj:
                continue
            if not pin_item.object_uuid:
                pin_item.object_uuid = get_or_create_object_uuid(obj)
                migrated_pins.append(f"{obj_name}:{vg_name}")
            if not pin_item.vg_hash and vg_name:
                h = compute_vg_hash(obj, vg_name)
                if h:
                    pin_item.vg_hash = str(h)
                    migrated_pins.append(f"{obj_name}:{vg_name}:hash")

    root = get_addon_data(scene)
    if hasattr(root, "state"):
        state = root.state

        # Merge pairs
        for pair in state.merge_pairs:
            if pair.object_a and not pair.object_a_uuid:
                obj = bpy.data.objects.get(pair.object_a)
                if obj:
                    pair.object_a_uuid = get_or_create_object_uuid(obj)
                    migrated_pairs.append(pair.object_a)
            if pair.object_b and not pair.object_b_uuid:
                obj = bpy.data.objects.get(pair.object_b)
                if obj:
                    pair.object_b_uuid = get_or_create_object_uuid(obj)
                    migrated_pairs.append(pair.object_b)

            # Inject UUIDs into cross_stitch_json and strip legacy name keys.
            # Run unconditionally (even if one UUID is empty) so stale
            # name keys never persist in the JSON.
            if pair.cross_stitch_json:
                try:
                    cs = json.loads(pair.cross_stitch_json)
                except ValueError as e:
                    raise ValueError(_unreadable_stitch(pair, e)) from e
                if not isinstance(cs, dict):
                    raise ValueError(_unreadable_stitch(pair, iface_("not an object")))
                changed = False
                if not cs.get("source_uuid") and pair.object_a_uuid:
                    sn = cs.get("source_name", "")
                    if sn == pair.object_a:
                        cs["source_uuid"] = pair.object_a_uuid
                        changed = True
                    elif sn == pair.object_b:
                        cs["source_uuid"] = pair.object_b_uuid
                        changed = True
                    # else: name was changed before migration — we
                    # cannot reliably guess which object is the
                    # source.  Leave source_uuid empty so the
                    # encoder skips this stitch instead of binding
                    # to the wrong object.
                if not cs.get("target_uuid") and pair.object_b_uuid:
                    tn = cs.get("target_name", "")
                    if tn == pair.object_a:
                        cs["target_uuid"] = pair.object_a_uuid
                        changed = True
                    elif tn == pair.object_b:
                        cs["target_uuid"] = pair.object_b_uuid
                        changed = True
                    # else: same — cannot determine target after
                    # rename.  Leave target_uuid empty.
                # Strip name keys unconditionally — they're no longer
                # used for lookup anywhere.
                if "source_name" in cs:
                    del cs["source_name"]
                    changed = True
                if "target_name" in cs:
                    del cs["target_name"]
                    changed = True
                if changed:
                    pair.cross_stitch_json = json.dumps(
                        cs, separators=(",", ":")
                    )
                    migrated_pairs.append("cross_stitch_json")

    total = (
        len(migrated_groups)
        + len(migrated_objects)
        + len(migrated_pins)
        + len(migrated_pairs)
    )
    if total > 0:
        parts = []
        if migrated_groups:
            parts.append(f"groups: {', '.join(migrated_groups)}")
        if migrated_objects:
            parts.append(f"objects: {', '.join(migrated_objects)}")
        if migrated_pins:
            parts.append(f"pins: {', '.join(migrated_pins)}")
        if migrated_pairs:
            parts.append(f"pairs: {', '.join(migrated_pairs)}")
        return iface_("Migrated {total} items ({parts}). Save to persist.").format(
            total=total, parts="; ".join(parts))
    return iface_("No migration needed — all items already have UUIDs.")




def migrate_scene_identifiers_if_needed(scene) -> str:
    """The load step: nothing when every record already has its UUID."""
    return migrate_scene_identifiers(scene) if needs_migration(scene) else ""
