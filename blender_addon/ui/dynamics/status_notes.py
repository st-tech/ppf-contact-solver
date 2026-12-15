# File: status_notes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The status lines the Dynamics panel computes from the scene: what a setting
# reaches, and what the build will refuse. The panel draws them and the MCP
# read tools return them, from this one place.
#
# A note is ``(icon, message, values)``: an untranslated message and the values
# its placeholders take. Everything here reads declarations only, so a draw may
# ask on every redraw.

from ...i18n.text import iface_

from ...core.hair_curves import pin_is_weighted
from ...core.utils import shape_key_mix_animated, validate_bend_shape_key_mix
from ...core.uuid_registry import _vg_slot_exists, get_object_by_uuid
from ...models.groups import (
    decode_vertex_group_identifier,
    group_missing_uv_object,
    multigrid_refusal,
    sand_radius_conflict,
    withdrawn_shell_model_refusal,
)
from ...models.material_maps import pin_tracks_rest_shape, wants_anisotropic_bending


def _note(icon: str, message: str, **values):
    return (icon, message, values)


def draw_note(layout, note) -> None:
    """Draw *note* as a panel label in the interface language."""
    icon, message, values = note
    text = iface_(message).format(**values) if values else message
    layout.label(text=text, icon=icon)


def note_dict(note) -> dict:
    """*note* as the MCP tools report it, in English."""
    icon, message, values = note
    return {
        "level": "error" if icon == "ERROR" else "info",
        "text": message.format(**values) if values else message,
    }


def translation_lock_note(assigned):
    if not assigned.lock_translation_enable:
        return None
    if assigned.lock_translation_all:
        # A zero axis is the CORRECT state to send for an all-axes lock, so
        # the zero warning must not fire here.
        return _note("INFO", "Axis is ignored while all translations are locked")
    if tuple(assigned.lock_translation_axis) == (0.0, 0.0, 0.0):
        return _note("ERROR", "Axis is zero; scene build will fail until it is non-zero")
    return None


def rotation_lock_note(assigned):
    if not assigned.lock_rotation_enable:
        return None
    if assigned.lock_rotation_all:
        # An all-axes rotation lock names no axis, so neither the axis nor its
        # whitelist / blacklist mode reaches the solver.
        return _note("INFO", "Axis and its mode are ignored while all rotations are locked")
    if tuple(assigned.lock_rotation_axis) == (0.0, 0.0, 0.0):
        return _note("ERROR", "Axis is zero; scene build will fail until it is non-zero")
    return None


def allowance_note(group, spec):
    """What an enabled, narrowed intersection allowance actually reaches."""
    from ...models.intersection_allowances import (
        allowance_fixed_on,
        allowed_object_uuids,
    )

    if allowance_fixed_on(group, spec):
        return None
    if not getattr(group, spec.enable_prop) or getattr(group, spec.all_objects_prop):
        return None
    reached = len(allowed_object_uuids(group, spec))
    total = len(getattr(group, spec.objects_prop))
    if reached == 0:
        if total == 0:
            return _note("ERROR", "No objects listed; this allowance covers none")
        held = {assigned.uuid: assigned.included
                for assigned in group.assigned_objects if assigned.uuid}
        listed = [item.uuid for item in getattr(group, spec.objects_prop)]
        if all(held.get(uid) is False for uid in listed):
            return _note("ERROR", "Listed objects have Include off; this allowance covers none")
        return _note("ERROR", "No listed entry reaches the solver; this allowance covers none")
    if reached != total:
        return _note("INFO", "{count} of {total} entries reach the solver",
                     count=reached, total=total)
    return None


def rest_shape_note(group, assigned):
    """The status of an object whose rest shape follows its shape-key mix."""
    if assigned.rest_shape_source != "SHAPE_KEY_MIX":
        return None
    obj = get_object_by_uuid(assigned.uuid) if assigned.uuid else None
    ok, message = validate_bend_shape_key_mix(obj)
    if not ok:
        return _note("ERROR", message)
    if group.object_type == "SHELL" and group.enable_strain_limit:
        return _note("ERROR", "Strain Limit is on: Transfer refuses this")
    if group.enable_plasticity:
        return _note("ERROR", "Plasticity is on: Transfer refuses this")
    if shape_key_mix_animated(obj):
        return _note("ACTION", "Mix is animated: the rest shape follows it")
    return _note("SHAPEKEY_DATA", "Mix is not animated: the rest shape is the current mix")


def bend_mix_note(group, assigned):
    """``(readable, note)`` for a shape-key-mix bending reference."""
    obj = get_object_by_uuid(assigned.uuid) if assigned.uuid else None
    ok, message = validate_bend_shape_key_mix(obj)
    if not ok:
        return False, _note("INFO", message)
    if not shape_key_mix_animated(obj):
        return True, _note(
            "SHAPEKEY_DATA", "Mix is not animated: the rest angle is the current mix")
    if group.object_type != "SHELL":
        return False, _note("ERROR", "An animated mix needs a Shell group")
    return True, _note("ACTION", "Mix is animated: the rest angle follows it")


def bend_shape_key_note(assigned):
    """Why a shape-key bending reference cannot be read, or None."""
    obj = get_object_by_uuid(assigned.uuid) if assigned.uuid else None
    if obj is None or obj.type != "MESH":
        return _note("INFO", "Shape-key rest angles need a mesh object")
    keys = obj.data.shape_keys
    if keys is None:
        return _note("INFO", "This object has no shape keys")
    name = assigned.bend_ref_shape_key
    if not name:
        return _note("ERROR", "No shape key set: Transfer refuses this object")
    if keys.key_blocks.get(name) is None:
        return _note("ERROR", "Missing shape key: {name}", name=name)
    return None


def bend_object_note(assigned):
    """Why a reference-object bending reference cannot be read, or None."""
    if assigned.bend_ref_uuid:
        if get_object_by_uuid(assigned.bend_ref_uuid) is not None:
            return None
        return _note("ERROR", "Missing: {name}",
                     name=assigned.bend_ref_name or assigned.bend_ref_uuid[:8])
    return _note("ERROR", "No reference set: Transfer refuses this object")


def bend_reference_note(group, assigned):
    """The rest-angle reference status of one object, whatever its source."""
    if group.bend_rest_angle_source != "FROM_REFERENCE":
        return None
    if assigned.bend_ref_source == "SHAPE_KEY":
        return bend_shape_key_note(assigned)
    if assigned.bend_ref_source == "SHAPE_KEY_MIX":
        return bend_mix_note(group, assigned)[1]
    return bend_object_note(assigned)


def exact_pin_above(group, pin_idx, pin_item) -> bool:
    """Whether a pin of the same object that holds exactly is listed above
    `pin_item`.

    The later pin wins a point two pins share, so such a pin loses its shared
    points to a pulling pin below it. That is so whether it is plain or
    carries a motion: a Roots pin captured to follow a moving head is the
    usual one. Reads no point data, so a draw may ask.
    """
    return any(
        earlier.object_uuid == pin_item.object_uuid and not earlier.use_pull
        for earlier in list(group.pin_vertex_groups)[:pin_idx]
    )


def pin_coverage_note(group, pin_item):
    """Why a SOLID pin's rest-pose tracking is greyed out for coverage."""
    if group.object_type != "SOLID":
        return None
    if not pin_item.full_pin_checked:
        return _note("INFO", "Click Refresh to check pin coverage")
    if not pin_item.full_pin_cached:
        return _note("INFO", "Pin every vertex to enable rest-pose tracking")
    return None


def pin_plasticity_note(group, pin_item):
    """A tracked rest shape and plasticity both rewrite the rest shape, so
    the transfer refuses the pair; from the predicate the encoder asks."""
    if pin_tracks_rest_shape(group, pin_item) and group.enable_plasticity:
        return _note(
            "ERROR",
            "Plasticity and rest-pose tracking cannot both be on; Transfer will refuse",
        )
    return None


def pin_weight_note(pin_item, obj):
    """What the per-point weights of a Hair Curves pin do. Nothing else on the
    row shows that a pin is weighted, and the weights do nothing until it
    pulls."""
    if obj is None or obj.type != "CURVES":
        return None
    name = decode_vertex_group_identifier(pin_item.name)[1]
    if not pin_is_weighted(obj, name):
        return None
    return _note(
        "INFO",
        "Each point is pulled with Strength x its weight"
        if pin_item.use_pull
        else "Weighted pin: turn on Pull for the weights to count",
    )


def pin_order_note(group, pin_idx, pin_item, obj):
    """The later pin wins a point two pins share, and hair gets its Roots pin
    first. A pull pin added after it that reaches the roots would hold them
    softly, so say which way the order cuts while it stands so."""
    if obj is None or obj.type != "CURVES" or not pin_item.use_pull:
        return None
    if not exact_pin_above(group, pin_idx, pin_item):
        return None
    return _note("INFO", "Pins above lose shared points to this one: move Roots below")


def pin_missing_note(pin_item, obj):
    """The pin list's "(Missing)" row: the object no longer carries the vertex
    group or point set the pin names."""
    name = decode_vertex_group_identifier(pin_item.name)[1]
    if obj is not None and _vg_slot_exists(obj, name):
        return None
    return _note("ERROR", "[{name}][{group}] (Missing)",
                 name=obj.name if obj is not None else "?", group=name)


def allowance_entry_notes(group, spec) -> list:
    """The narrowed-object rows that reach nothing, as the list draws them."""
    from ...models.intersection_allowances import allowance_fixed_on

    if (allowance_fixed_on(group, spec) or not getattr(group, spec.enable_prop)
            or getattr(group, spec.all_objects_prop)):
        return []
    members = {assigned.uuid for assigned in group.assigned_objects}
    notes = []
    for item in getattr(group, spec.objects_prop):
        obj = get_object_by_uuid(item.uuid) if item.uuid else None
        if obj is None:
            notes.append(_note("ERROR", "{name} (Missing)", name=item.name))
        elif item.uuid not in members:
            notes.append(_note("ERROR", "{name} (Not in Group)", name=obj.name))
    return notes


def pin_notes(group, pin_idx, pin_item) -> list:
    """Every status line the panel draws about one pin's settings."""
    obj = get_object_by_uuid(pin_item.object_uuid) if pin_item.object_uuid else None
    found = (
        pin_missing_note(pin_item, obj),
        pin_coverage_note(group, pin_item),
        pin_plasticity_note(group, pin_item),
        pin_weight_note(pin_item, obj),
        pin_order_note(group, pin_idx, pin_item, obj),
    )
    return [note for note in found if note is not None]


def shell_model_note(group):
    """A .blend or profile can still load a model the picker withdrew, which
    draws as a blank row; say what the transfer will do, from the predicate the
    encoder asks."""
    if group.object_type != "SHELL" or withdrawn_shell_model_refusal(group) is None:
        return None
    return _note("ERROR", "Stable NeoHookean is not offered for shells; Transfer will refuse")


def inter_object_note(group):
    """Self versus inter-object is decided per object, so two objects of one
    group are covered by neither the self nor the inter-group allowance."""
    if ((group.allow_self_intersection or group.allow_inter_group_intersection)
            and not group.allow_inter_object_intersection
            and len(group.assigned_objects) > 1):
        return _note("INFO", "Two objects in one group are an inter-object pair")
    return None


def missing_uv_note(group):
    """Anisotropic bending reads each face's UV direction."""
    if group.object_type != "SHELL" or not wants_anisotropic_bending(group):
        return None
    obj = group_missing_uv_object(group)
    if obj is None:
        return None
    return _note("ERROR", "{name} has no UV map", name=obj.name)


def shrink_strain_note(group):
    if (group.object_type != "SHELL" or not group.enable_strain_limit
            or (group.shrink_x == 1.0 and group.shrink_y == 1.0)):
        return None
    return _note("ERROR", "Shrink/extend disables strain limiting")


def sand_radius_note(group):
    """The group is solved at one radius, so the transfer refuses grains
    converted at several; from the predicate the encoder asks."""
    if group.object_type != "SAND" or sand_radius_conflict(group) is None:
        return None
    return _note("ERROR", "Grains were converted at different radii; Transfer will refuse")


def multigrid_note(scene, state):
    if multigrid_refusal(scene, state) is None:
        return None
    return _note("ERROR", "Multigrid does not solve PDRD groups; Transfer will refuse")


def scene_gravity_off_note(scene, state):
    if not state.use_scene_gravity or scene.use_gravity:
        return None
    return _note("INFO", "Gravity is turned off in the Scene Settings")


def scene_notes(scene, state) -> list:
    """The status lines of the Scene Configuration panel."""
    found = (multigrid_note(scene, state), scene_gravity_off_note(scene, state))
    return [note for note in found if note is not None]


def pin_capture_note(group, pin_item, obj):
    """The line under a pin's Capture Deformation button while it holds no
    cache. A STATIC or PDRD group draws no such button."""
    from .pin_capture_ops import pin_has_captured_anim, pin_object_supports_capture

    if group.object_type in ("STATIC", "PDRD") or pin_has_captured_anim(pin_item):
        return None
    hair = obj is not None and obj.type == "CURVES"
    if pin_object_supports_capture(obj):
        return _note(
            "INFO",
            "This hair moves; capture so its pin follows" if hair
            else "Deforming modifier detected; capture to encode",
        )
    return _note(
        "INFO",
        "Nothing moves this pin's hair object" if hair
        else "No deforming modifier on this pin's object",
    )


def group_notes(group) -> list:
    """Every group-wide status line of the Material Params box."""
    from ...models.intersection_allowances import (
        INTERSECTION_ALLOWANCES,
        allowance_offered,
    )

    found = []
    for spec in INTERSECTION_ALLOWANCES:
        if allowance_offered(group, spec):
            found.append(allowance_note(group, spec))
            found.extend(allowance_entry_notes(group, spec))
    found.append(inter_object_note(group))
    found.append(shell_model_note(group))
    found.append(missing_uv_note(group))
    found.append(shrink_strain_note(group))
    found.append(sand_radius_note(group))
    return [note for note in found if note is not None]
