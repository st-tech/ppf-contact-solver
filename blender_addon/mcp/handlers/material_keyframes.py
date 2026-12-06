# File: handlers/material_keyframes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP tools for keyframing a group's material sliders: the keyframe button an
# artist presses beside a slider (Shrink, Friction, Young's Modulus, a PDRD
# body's Restitution, the contact distances). The solver reads such a curve as
# a per-frame material schedule (``core/encoder/param_anim.py``), and which
# sliders it reads is the encoder's own rule, ``keyable_material_props``, so a
# key these tools write is one Transfer samples.

import bpy  # pyright: ignore

from ...core.encoder.param_anim import keyable_material_props
from ...core.utils import get_id_fcurves
from ...models.groups import get_group_slot_index
from ...models.material_locks import LOCKABLE_MATERIAL_PROPS, is_locked
from ..decorators import MCPError, group_handler
from .group import _check_material_value, get_active_group_by_uuid_helper


def _keyable(group) -> dict:
    """``{property: solver key}`` the group's type animates, or a refusal."""
    keyable = keyable_material_props(group)
    if not keyable:
        if group.object_type == "ROD":
            raise MCPError(
                "A ROD group's material is not animated: the solver carries a "
                "per-frame material table for triangles only"
            )
        raise MCPError(f"A {group.object_type} group has no keyframable material slider")
    return keyable


def _check_property(group, name: str) -> str:
    keyable = _keyable(group)
    if name not in keyable:
        raise MCPError(
            f"'{name}' is not keyframable on a {group.object_type} group; "
            f"its keyframable sliders are: {', '.join(sorted(keyable))}"
        )
    return name


def _data_path(group, name: str) -> str:
    slot = get_group_slot_index(bpy.context.scene, group.uuid)
    return f"zozo_contact_solver.object_group_{slot}.{name}"


def _keys_of(group) -> dict:
    """``{property: [{frame, value}]}`` for every keyed slider of *group*."""
    prefix = _data_path(group, "")
    out = {}
    for fcurve in get_id_fcurves(bpy.context.scene):
        if not fcurve.data_path.startswith(prefix):
            continue
        name = fcurve.data_path[len(prefix):]
        out[name] = [
            {"frame": float(point.co[0]), "value": float(point.co[1])}
            for point in fcurve.keyframe_points
        ]
    return out


@group_handler
def list_group_material_keyframes(group_uuid: str):
    """List a group's keyframed material sliders and the ones it can keyframe.

    `keyframable` names the sliders whose keyframes the solver reads for this
    group's type, which is what set_group_material_keyframe accepts: on a
    SHELL most of its material, on a SOLID its friction, its contact gap and
    offset and its shrink, on a PDRD group its friction and restitution and
    on a STATIC group its contact distances. A ROD's material is not
    animated. The contact gap and offset are the absolute or the relative
    pair, whichever the group authors them in. `keyframes` maps each keyed
    slider to its keys, frame and value, in the slider's own units.

    Args:
        group_uuid: UUID of the group to report
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    return {
        "group_uuid": group_uuid,
        "object_type": group.object_type,
        "keyframable": sorted(keyable_material_props(group)),
        "keyframes": _keys_of(group),
    }


@group_handler
def set_group_material_keyframe(
    group_uuid: str, property_name: str, frame: int, value: float,
):
    """Keyframe one of a group's material sliders at a frame.

    The slider takes `value` and a keyframe is inserted at `frame`, as the
    keyframe button beside it does, replacing a key already at that frame.
    Between keys the solver follows the curve Blender draws, sampled at every
    solve frame. list_group_material_keyframes names the sliders this
    group's type animates; any other is refused, as is a value outside the
    slider's own range, and so is a slider whose padlock is closed, as its
    disabled field is (set_group_material_locks opens it). A keyframed shrink
    rebuilds the rest shape every step, so it is refused beside a Strain
    Limit on its group, and beside
    Plasticity or a pin tracking its rest shape on any group, with the reason
    Transfer would give.

    Args:
        group_uuid: UUID of the group
        property_name: The slider to keyframe, as
            list_group_material_keyframes names it (for example shrink_x,
            friction or pdrd_restitution)
        frame: Blender frame the key sits on
        value: The slider's value at that frame, in its own units
    """
    from ...core.encoder.param_anim import refuse_shrink_conflicts
    from ...models.groups import iterate_active_object_groups

    group = get_active_group_by_uuid_helper(group_uuid)
    name = _check_property(group, property_name)
    if name in LOCKABLE_MATERIAL_PROPS and is_locked(group, name):
        raise MCPError(
            f"'{name}' is locked on group {group_uuid}, so it takes no new "
            "value; unlock it with set_group_material_locks first"
        )
    _check_material_value(group, name, value)
    # Transfer's own check, asked of the scene as it will be once this slider
    # is keyed: the check reads which sliders carry a curve, never its values.
    scene = bpy.context.scene
    by_path = {fcurve.data_path: fcurve for fcurve in get_id_fcurves(scene)}
    by_path.setdefault(_data_path(group, name), None)
    try:
        refuse_shrink_conflicts(scene, list(iterate_active_object_groups(scene)), by_path)
    except ValueError as exc:
        raise MCPError(str(exc)) from None
    setattr(group, name, value)
    group.keyframe_insert(data_path=name, frame=frame)
    return {
        "message": f"Keyframed {name} = {getattr(group, name)} at frame {frame}",
        "group_uuid": group_uuid,
        "property_name": name,
        "keyframes": _keys_of(group).get(name, []),
    }


@group_handler
def remove_group_material_keyframe(group_uuid: str, property_name: str, frame: int):
    """Remove one keyframe from a group's material slider.

    With its last key gone the slider holds its value again for the whole
    solve. Refused when the slider has no key at that frame.

    Args:
        group_uuid: UUID of the group
        property_name: The keyed slider, as list_group_material_keyframes
            names it
        frame: Blender frame of the key to remove
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    keys = _keys_of(group).get(property_name, [])
    if not any(int(round(k["frame"])) == int(frame) for k in keys):
        frames = [k["frame"] for k in keys]
        raise MCPError(
            f"'{property_name}' has no keyframe at frame {frame}"
            + (f"; its keys are at {frames}" if frames else "")
        )
    group.keyframe_delete(data_path=property_name, frame=frame)
    return {
        "message": f"Removed the {property_name} keyframe at frame {frame}",
        "group_uuid": group_uuid,
        "property_name": property_name,
        "keyframes": _keys_of(group).get(property_name, []),
    }
