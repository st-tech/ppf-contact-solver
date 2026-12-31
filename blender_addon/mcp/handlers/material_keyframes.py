# File: handlers/material_keyframes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP tools for keyframing sliders: the scene settings of Scene Configuration,
# and a group's material sliders, the keyframe button an artist presses beside
# a slider (Shrink, Friction, Young's Modulus, a PDRD
# body's Restitution, the contact distances). The solver reads such a curve as
# a per-frame material schedule (``core/encoder/param_anim.py``), and which
# sliders it reads is the encoder's own rule, ``keyable_material_props``, so a
# key these tools write is one Transfer samples.

import functools
import math
from typing import Literal, Optional

import bpy  # pyright: ignore
import numpy as np

from ...core.encoder.param_anim import keyable_material_props
from ...core.encoder.scene_anim import (
    KEYABLE_SCENE_SETTINGS,
    REPLACEABLE_SETTINGS,
    keyed_scene_settings,
    setting_not_in_use,
)
from ...core.utils import check_vec3, get_id_fcurves, keyframe_frames
from ...models.groups import get_addon_data, get_group_slot_index, owner_data_path
from ...models.material_locks import LOCKABLE_MATERIAL_PROPS, is_locked
from ..decorators import MCPError, group_handler, mcp_handler
from ..rna_bindings import value_refusal
from .group import (
    _check_material_value,
    get_active_group_by_uuid_helper,
    refuse_unshown_material,
)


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
    """``{property: [{frame, value, interpolation, easing}]}`` for every keyed slider
    of *group*."""
    prefix = _data_path(group, "")
    out = {}
    for fcurve in get_id_fcurves(bpy.context.scene):
        if not fcurve.data_path.startswith(prefix):
            continue
        name = fcurve.data_path[len(prefix):]
        out[name] = [
            {"frame": float(point.co[0]), "value": float(point.co[1]),
             "interpolation": point.interpolation, "easing": point.easing}
            for point in fcurve.keyframe_points
        ]
    return out


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_group_material_keyframes
@group_handler
def list_group_material_keyframes(group_uuid: str):
    """List a group's keyframed material sliders and the ones it can keyframe.

    `keyframable` lists what set_group_material_keyframe accepts for this group's type:

    - SHELL: most of its material.
    - SOLID: friction, contact gap, contact offset and shrink.
    - PDRD: friction, restitution and contact distances.
    - STATIC: contact distances.
    - ROD, SAND: nothing.

    Contact gap and offset are the absolute or relative pair, as the group authors them. `keyframes` maps each keyed slider to its keys: frame, value (slider units), interpolation and easing.

    Args:
        group_uuid: UUID of the group.
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    return {
        "group_uuid": group_uuid,
        "object_type": group.object_type,
        "keyframable": sorted(keyable_material_props(group)),
        "keyframes": _keys_of(group),
    }


def _refuse_unkeyable(owner, path: str, verb: str) -> None:
    """Refuse a key written to, or taken from, a curve Blender will not edit.

    Blender inserts no key into, and deletes none from, an F-curve whose
    channel is locked (its padlock in the Graph Editor or Dope Sheet, or its
    channel group's), one baked to samples, or one in an action linked from
    another .blend: it prints a warning and goes on. The call would report a
    key it never wrote, and the value written beside it would stand, so it is
    refused first, with nothing written. *path* is the property's path from
    *owner*.
    """
    full = owner_data_path(owner, path)
    scene = owner.id_data
    for fcurve in get_id_fcurves(scene):
        if fcurve.data_path != full:
            continue
        if fcurve.lock or (fcurve.group is not None and fcurve.group.lock):
            raise MCPError(
                f"The F-curve of '{path}' is locked (the padlock of its "
                "channel, or of its channel group, in the Graph Editor or "
                f"Dope Sheet), so Blender {verb} no key on it; unlock the "
                "channel first. Nothing was written."
            )
        if len(fcurve.sampled_points):
            raise MCPError(
                f"The F-curve of '{path}' is baked to samples, so Blender "
                f"{verb} no key on it; turn it back into keyframes (Channel > "
                "Samples to Keys in the Graph Editor) first. Nothing was "
                "written."
            )
        action = fcurve.id_data
        if getattr(action, "library", None) is not None:
            raise MCPError(
                f"The F-curve of '{path}' is in action '{action.name}', linked "
                f"from another .blend, so Blender {verb} no key on it. "
                "Nothing was written."
            )


def _insert_key(owner, path: str, value, frame: int) -> None:
    """Write *value* to *owner*'s *path* and key it at *frame*, or refuse
    with the value put back: Blender reports a key it could not insert only
    by returning False."""
    _refuse_unkeyable(owner, path, "inserts")
    previous = getattr(owner, path)
    if hasattr(previous, "__len__") and not isinstance(previous, str):
        previous = tuple(previous)
    setattr(owner, path, value)
    if not owner.id_data.keyframe_insert(
            data_path=owner_data_path(owner, path), frame=frame):
        setattr(owner, path, previous)
        raise MCPError(
            f"Blender inserted no keyframe on '{path}' at frame {frame}; "
            "nothing was written"
        )


# Blender's own choices for a key's interpolation (Graph Editor: Key >
# Interpolation Mode, T), in the order its menu lists them, read from the
# keyframe type so a mode a later Blender adds is offered too.
_INTERPOLATIONS = tuple(
    item.identifier
    for item in bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items
)


# Graph Editor: Key > Easing (Ctrl+E). It shapes the segment of the easing
# interpolation modes only: CONSTANT, LINEAR and BEZIER ignore it.
_EASINGS = tuple(
    item.identifier
    for item in bpy.types.Keyframe.bl_rna.properties["easing"].enum_items
)
_NO_EASING = ("CONSTANT", "LINEAR", "BEZIER")


def _refuse_idle_easing(interpolation, easing) -> None:
    """Refuse an easing no interpolation of the key reads, before anything is
    written: a key keeps its easing but the curve ignores it."""
    if easing is None:
        return
    if interpolation is None:
        raise MCPError(
            "easing needs an interpolation to ease: name one of "
            f"{', '.join(i for i in _INTERPOLATIONS if i not in _NO_EASING)}"
        )
    if interpolation in _NO_EASING:
        raise MCPError(
            f"{interpolation} ignores easing, so it would change nothing; "
            "leave easing out or name an easing interpolation such as SINE"
        )


def _set_key_interpolation(
    owner, path: str, frame: int, interpolation: Optional[str],
    easing: Optional[str] = None,
) -> None:
    """Set *interpolation* and *easing* on the key of *owner*'s *path* at
    *frame*, on every curve of the property, as Interpolation Mode and Easing
    do to selected keys. They shape the segment from that key to the next."""
    full = owner_data_path(owner, path)
    done = 0
    for fcurve in get_id_fcurves(owner.id_data):
        if fcurve.data_path != full:
            continue
        for point in _points_at(fcurve, int(frame)):
            if interpolation is not None:
                point.interpolation = interpolation
            if easing is not None:
                point.easing = easing
            done += 1
        fcurve.update()
    if not done:
        raise MCPError(
            f"Blender kept no key of '{path}' at frame {frame} to set "
            f"{interpolation} on"
        )


def _delete_keys(owner, path: str, frames) -> None:
    """Delete *owner*'s keys on *path* at each of *frames*, or refuse with
    none deleted."""
    _refuse_unkeyable(owner, path, "deletes")
    full = owner_data_path(owner, path)
    for frame in frames:
        if not owner.id_data.keyframe_delete(data_path=full, frame=frame):
            raise MCPError(
                f"Blender deleted no keyframe of '{path}' at frame {frame}"
            )


def _holds_value(group, name: str, value) -> bool:
    """Whether *group* already holds *value* in *name*, compared as the
    property stores it: a float slider holds the single-precision image of
    the number written, so 0.3 is what a slider showing 0.3 holds."""
    from .group import _material_property, _property_image

    prop = _material_property(group, name)
    held = getattr(group, name)
    if prop.type in ("FLOAT", "INT") and isinstance(value, int | float):
        return _property_image(prop, value) == float(held)
    return held == value


def _check_frame(frame: int) -> None:
    """Refuse a frame before the earliest the simulation can start on, or
    past the last a timeline holds.

    A key is a Blender frame, and Starting Frame (min 0) is the earliest
    Blender frame simulated time zero can sit on, so a simulation starting at
    0 is keyed at 0, as Insert Keyframe does with the timeline there. A key
    before it can never be the first value a solve samples. Insert Keyframe
    keys the current frame, which stops at the timeline's last, and no solve
    samples a later one.
    """
    from ...core.limits import frame_past_timeline_refusal

    earliest = get_addon_data(bpy.context.scene).state.bl_rna.properties[
        "frame_start"].hard_min
    if frame < earliest:
        raise MCPError(f"frame must be at least {earliest}, got {frame}")
    refusal = frame_past_timeline_refusal("frame", frame)
    if refusal is not None:
        raise MCPError(refusal)


# [node] material
# [feature] tool:set_group_material_keyframe
@group_handler
def set_group_material_keyframe(
    group_uuid: str, property_name: str, frame: int, value: float,
    interpolation: Optional[Literal[_INTERPOLATIONS]] = None,
    easing: Optional[Literal[_EASINGS]] = None,
):
    """Keyframe one of a group's material sliders at a frame.

    Sets `value` and inserts a key at `frame`, replacing any key there. Between keys the solver follows Blender's curve, sampled every solve frame.

    Refused:

    - a slider not listed by list_group_material_keyframes, or hidden in the panel;
    - a value outside the slider's range;
    - a new value for a padlocked slider (set_group_material_locks opens it). Keying its current value works;
    - a shrink, beside Strain Limit on its group, or beside Plasticity or a rest-shape-tracking pin on any group;
    - easing without an interpolation that eases (not CONSTANT, LINEAR or BEZIER).

    Args:
        group_uuid: UUID of the group.
        property_name: Slider name from list_group_material_keyframes (e.g. shrink_x, friction, pdrd_restitution).
        frame: Blender frame of the key, at most 1048574.
        value: Value at that frame, in the slider's units.
        interpolation: Curve from this key to the next. CONSTANT steps, others ease. Omit for Blender's default.
        easing: AUTO, EASE_IN, EASE_OUT or EASE_IN_OUT, as the Graph Editor's Easing sets. Needs an interpolation that eases, such as SINE.
    """
    from ...core.encoder.param_anim import refuse_shrink_conflicts
    from ...models.groups import iterate_active_object_groups

    _check_frame(frame)
    _refuse_idle_easing(interpolation, easing)
    group = get_active_group_by_uuid_helper(group_uuid)
    name = _check_property(group, property_name)
    # The padlock disables the field and leaves the keyframe button beside it
    # live, so a locked slider is keyed at the value it holds and at no other.
    if (name in LOCKABLE_MATERIAL_PROPS and is_locked(group, name)
            and not _holds_value(group, name, value)):
        raise MCPError(
            f"'{name}' is locked on group {group_uuid}, so it takes no new "
            f"value: it holds {getattr(group, name)}, which is the one value "
            "it can be keyed at; unlock it with set_group_material_locks first"
        )
    _check_material_value(group, name, value)
    refuse_unshown_material(group, {name: value})
    # Transfer's own check, asked of the scene as it will be once this slider
    # is keyed: the check reads which sliders carry a curve, never its values.
    scene = bpy.context.scene
    by_path = {fcurve.data_path: fcurve for fcurve in get_id_fcurves(scene)}
    by_path.setdefault(_data_path(group, name), None)
    try:
        refuse_shrink_conflicts(scene, list(iterate_active_object_groups(scene)), by_path)
    except ValueError as exc:
        raise MCPError(str(exc)) from None
    _insert_key(group, name, value, frame)
    if interpolation is not None:
        _set_key_interpolation(group, name, frame, interpolation, easing)
    return {
        "message": f"Keyframed {name} = {getattr(group, name)} at frame {frame}",
        "group_uuid": group_uuid,
        "property_name": name,
        "keyframes": _keys_of(group).get(name, []),
    }


# [node] material
# [feature] tool:remove_group_material_keyframe
@group_handler
def remove_group_material_keyframe(group_uuid: str, property_name: str, frame: int):
    """Remove one keyframe from a group's material slider.

    With no keys left, the slider holds its value for the whole solve. Refused when there is no key at that frame.

    Args:
        group_uuid: UUID of the group.
        property_name: Keyed slider, as named by list_group_material_keyframes.
        frame: Blender frame of the key to remove.
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    keys = _keys_of(group).get(property_name, [])
    if not any(int(round(k["frame"])) == int(frame) for k in keys):
        frames = [k["frame"] for k in keys]
        raise MCPError(
            f"'{property_name}' has no keyframe at frame {frame}"
            + (f"; its keys are at {frames}" if frames else "")
        )
    # At each key's own time: one between whole frames is listed under the
    # nearest, and deleting at the whole frame would leave it.
    _delete_keys(group, property_name, [
        key["frame"] for key in keys if int(round(key["frame"])) == int(frame)])
    return {
        "message": f"Removed the {property_name} keyframe at frame {frame}",
        "group_uuid": group_uuid,
        "property_name": property_name,
        "keyframes": _keys_of(group).get(property_name, []),
    }


# ---------------------------------------------------------------------------
# Scene settings
# ---------------------------------------------------------------------------


def _scene_keys(scene) -> dict:
    """``{setting: [{frame, value, interpolation, easing}]}`` for every keyed scene
    setting."""
    keyed = keyed_scene_settings(scene)
    state = get_addon_data(scene).state
    out = {}
    for name, prop in KEYABLE_SCENE_SETTINGS.items():
        curves = keyed.get(prop)
        if not curves:
            continue
        length = state.bl_rna.properties[prop].array_length
        frames = sorted({float(p.co[0]) for c in curves for p in c.keyframe_points})
        by_index = {c.array_index: c for c in curves}
        kinds_at, eases_at = {}, {}
        for curve in curves:
            for p in curve.keyframe_points:
                kinds_at.setdefault(p.co[0], set()).add(p.interpolation)
                eases_at.setdefault(p.co[0], set()).add(p.easing)
        rows = []
        for frame in frames:
            if length:
                static = getattr(state, prop)
                value = [
                    float(by_index[i].evaluate(frame)) if i in by_index
                    else float(static[i])
                    for i in range(length)
                ]
            else:
                value = float(curves[0].evaluate(frame))
            kinds, eases = kinds_at[frame], eases_at[frame]
            rows.append({
                "frame": frame, "value": value,
                # The key's interpolation and easing, which shape the segment
                # to the next key; MIXED when a Graph Editor edit gave the
                # components of one vector key different ones.
                "interpolation": kinds.pop() if len(kinds) == 1 else "MIXED",
                "easing": eases.pop() if len(eases) == 1 else "MIXED",
            })
        out[name] = rows
    return out


_WIND_PROPS = ("wind_direction", "wind_strength")


@functools.cache
def _point_settings() -> tuple:
    """``(name, numpy type, numbers a key)`` of every setting of a keyframe
    point that can be written. ``co_ui`` is ``co`` again, moving the handles
    along. The handle types come first: a point given an automatic one would
    otherwise recompute the handles written before it."""
    kinds = {"FLOAT": np.float32, "ENUM": np.int32, "INT": np.int32, "BOOLEAN": bool}
    found = [(prop.identifier, kinds[prop.type], getattr(prop, "array_length", 0) or 1)
             for prop in bpy.types.Keyframe.bl_rna.properties
             if not prop.is_readonly and prop.identifier not in ("rna_type", "co_ui")]
    return tuple(sorted(found, key=lambda row: not row[0].endswith("_type")))


def _saved_points(fcurve) -> dict:
    """Every writable setting of *fcurve*'s keyframe points, to put them back
    as they were. Read in bulk: every edit of a schedule keeps the whole of it,
    so key by key the cost of a schedule grew with the square of its keys."""
    points = fcurve.keyframe_points
    saved = {}
    for name, kind, width in _point_settings():
        saved[name] = np.empty(len(points) * width, dtype=kind)
        points.foreach_get(name, saved[name])
    return saved


def _restore_points(fcurve, saved: dict) -> None:
    """Put *fcurve*'s keyframe points back to *saved* (:func:`_saved_points`)."""
    points = fcurve.keyframe_points
    points.clear()
    points.add(len(saved["co"]) // 2)
    for name, values in saved.items():
        points.foreach_set(name, values)


def _points_at(fcurve, frame: int) -> list:
    """*fcurve*'s keyframe points at *frame*; one between whole frames counts
    for the nearest."""
    points = fcurve.keyframe_points
    return [points[int(i)] for i in np.flatnonzero(np.rint(keyframe_frames(fcurve)) == frame)]


def _refuse_wind_key_change(
    scene, state, prop_name: str, frame, new=None, interpolation=None,
    easing=None,
) -> None:
    """Refuse a wind key write or removal that leaves a zero-length wind
    direction carrying a strength at a frame Transfer samples.

    The curves the call leaves are measured before the key is written: the
    key goes into the F-curves already there and is taken out again, and a
    component with no curve yet holds the new value alone. *new* is the value
    keyed at *frame*, or None to remove the keys there. *interpolation* is
    the one the new key is given, None for the one Blender gives it, and the
    same for *easing*. Nothing
    stays written.
    """
    if prop_name not in _WIND_PROPS:
        return
    from ...core.encoder.scene_anim import ConstantCurve, wind_sample_refusal
    from ._helpers import refuse_zero_directions

    length = state.bl_rna.properties[prop_name].array_length
    curves = {c.array_index: c for c in keyed_scene_settings(scene).get(prop_name, [])}
    saved = {i: _saved_points(c) for i, c in curves.items()}
    probes = {}
    try:
        for i in range(max(length, 1)):
            fc = curves.get(i)
            if new is None:
                if fc is not None:
                    for kp in reversed(_points_at(fc, int(frame))):
                        fc.keyframe_points.remove(kp)
                continue
            value = float(new[i]) if length else float(new)
            if fc is None:
                probes[(prop_name, i)] = ConstantCurve(value)
            else:
                point = fc.keyframe_points.insert(frame, value)
                if interpolation is not None:
                    point.interpolation = interpolation
                if easing is not None:
                    point.easing = easing
                fc.update()
        # A keyed field is driven by its curve, which the probe carries, so
        # the value written beside the key is not what Transfer reads.
        refusal = wind_sample_refusal(
            scene, state, probes, () if new is None else (frame,))
    finally:
        for i, fc in curves.items():
            _restore_points(fc, saved[i])
    refuse_zero_directions([refusal])


def _scene_property(name: str) -> str:
    if name not in KEYABLE_SCENE_SETTINGS:
        raise MCPError(
            f"'{name}' is not a keyframable scene setting; the keyframable "
            f"ones are: {', '.join(sorted(KEYABLE_SCENE_SETTINGS))}"
        )
    return KEYABLE_SCENE_SETTINGS[name]


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_scene_keyframes
@mcp_handler
def list_scene_keyframes():
    """List the keyframed scene settings and the ones that can be keyframed.

    These are gravity, wind_direction, wind_strength, air_density, air_friction, vertex_air_damp and step_size. `keyframes` maps each keyed one to frame, value and interpolation. Vector values have three numbers. Interpolation reads MIXED when a vector's components differ.
    """
    return {
        "keyframable": sorted(KEYABLE_SCENE_SETTINGS),
        "keyframes": _scene_keys(bpy.context.scene),
    }


# [node] scene_settings
# [feature] tool:set_scene_keyframe
@mcp_handler
def set_scene_keyframe(
    setting: str,
    frame: int,
    value: float | None = None,
    vector: list[float] | None = None,
    interpolation: Optional[Literal[_INTERPOLATIONS]] = None,
    easing: Optional[Literal[_EASINGS]] = None,
):
    """Keyframe a scene setting at a frame.

    Sets the value and inserts a key at `frame`, replacing any key there. Between keys the solver follows Blender's curve, sampled every solve frame.

    Refused:

    - a value outside the field's range;
    - gravity under Take Gravity from Scene;
    - a setting with an unconverted list from an older file (remove_dynamic_param drops it);
    - a wind key leaving zero-length wind_direction with nonzero wind_strength, at a key or Transfer sample, interpolation and easing included;
    - easing without an interpolation that eases (not CONSTANT, LINEAR or BEZIER).

    Args:
        setting: gravity, wind_direction, wind_strength, air_density, air_friction, vertex_air_damp or step_size.
        frame: Blender frame of the key, at most 1048574.
        value: For every setting but gravity and wind_direction.
        vector: [x, y, z], for gravity and wind_direction.
        interpolation: Curve from this key to the next. CONSTANT steps, others ease. Omit for Blender's default.
        easing: AUTO, EASE_IN, EASE_OUT or EASE_IN_OUT, as the Graph Editor's Easing sets. Needs an interpolation that eases, such as SINE.
    """
    _check_frame(frame)
    _refuse_idle_easing(interpolation, easing)
    prop_name = _scene_property(setting)
    scene = bpy.context.scene
    state = get_addon_data(scene).state
    prop = state.bl_rna.properties[prop_name]
    wanted, other = ("vector", "value") if prop.array_length else ("value", "vector")
    given = {"value": value, "vector": vector}
    if given[wanted] is None or given[other] is not None:
        raise MCPError(f"'{setting}' takes {wanted}, and not {other}")
    new = given[wanted]
    if prop.array_length:
        new = check_vec3("vector", new, MCPError)
    elif not math.isfinite(new):
        raise MCPError(f"value must be a finite number, got {new!r}")
    refusal = value_refusal(prop, wanted, new)
    if refusal is not None:
        raise MCPError(refusal)
    refusal = setting_not_in_use(
        REPLACEABLE_SETTINGS.get(prop_name, ""),
        lambda name: getattr(state, name))
    if refusal:
        raise MCPError(refusal)
    drives = {
        "GRAVITY": ("gravity_3d",),
        "WIND": ("wind_direction", "wind_strength"),
        "AIR_DENSITY": ("air_density",),
        "AIR_FRICTION": ("air_friction",),
        "VERTEX_AIR_DAMP": ("vertex_air_damp",),
        "STEP_SIZE": ("step_size",),
    }
    for item in state.dyn_params:
        if len(item.keyframes) >= 2 and prop_name in drives.get(item.param_type, ()):
            raise MCPError(
                f"An older file's keyframe list schedules {item.param_type}, which "
                f"a keyframe on '{setting}' would silently replace; remove it "
                "with remove_dynamic_param first"
            )
    _refuse_unkeyable(state, prop_name, "inserts")
    _refuse_wind_key_change(
        scene, state, prop_name, frame, new, interpolation, easing)
    _insert_key(state, prop_name, new, frame)
    if interpolation is not None:
        _set_key_interpolation(state, prop_name, frame, interpolation, easing)
    return {
        "message": f"Keyframed {setting} at frame {frame}",
        "setting": setting,
        "keyframes": _scene_keys(scene).get(setting, []),
    }


# [node] scene_settings
# [feature] tool:remove_scene_keyframe
@mcp_handler
def remove_scene_keyframe(setting: str, frame: int):
    """Remove one keyframe from a scene setting.

    With no keys left, the setting holds its value for the whole solve. Refused when there is no key at that frame. Also refused if removing a wind key leaves zero-length wind_direction with nonzero wind_strength at a Transfer sample.

    Args:
        setting: Keyed setting, as named by list_scene_keyframes.
        frame: Blender frame of the key to remove.
    """
    prop_name = _scene_property(setting)
    scene = bpy.context.scene
    keys = _scene_keys(scene).get(setting, [])
    if not any(int(round(k["frame"])) == int(frame) for k in keys):
        frames = [k["frame"] for k in keys]
        raise MCPError(
            f"'{setting}' has no keyframe at frame {frame}"
            + (f"; its keys are at {frames}" if frames else "")
        )
    state = get_addon_data(scene).state
    _refuse_unkeyable(state, prop_name, "deletes")
    _refuse_wind_key_change(scene, state, prop_name, frame)
    # At each key's own time: one between whole frames is listed under the
    # nearest, and deleting at the whole frame would leave it.
    _delete_keys(state, prop_name, [
        key["frame"] for key in keys if int(round(key["frame"])) == int(frame)])
    return {
        "message": f"Removed the {setting} keyframe at frame {frame}",
        "setting": setting,
        "keyframes": _scene_keys(scene).get(setting, []),
    }
