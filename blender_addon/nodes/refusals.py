# File: nodes/refusals.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the tools an Apply calls would refuse, asked before anything is written,
# so Check says it and Apply leaves no setup half made. Each answer comes from
# the tool's own function, judged for an object that holds what a new one does,
# which is what Apply writes onto.

from __future__ import annotations

import inspect

import bpy  # pyright: ignore

from ..core.direction_pairs import rna_defaults, wind_refusal
from ..core.encoder.scene_anim import REPLACEABLE_SETTINGS, setting_not_in_use
from ..i18n.text import iface_

# Settings whose tool refuses a call that names nothing. A node with none of
# them set asks for what a new object holds.
MAY_SAY_NOTHING = ("object_locks", "tetrahedralizer")


class Group:
    """The group as Apply will have made it."""

    def __init__(self, object_type: str, name: str = ""):
        self.object_type = object_type
        self.label = f"'{name}'"  # A refusal names it where a tool names the UUID.
        self.use_collision_windows = True
        self.bend_rest_angle_source = "FROM_REFERENCE"  # Planner._reads_reference judges it.


class _NewAssigned:
    """An object as a group holds it before any setting is written."""

    def __init__(self):
        from ..ui.state_types import AssignedObject

        self.bl_rna = AssignedObject.bl_rna
        self.__dict__.update(rna_defaults(AssignedObject.bl_rna))


def refusal(check) -> str:
    """What *check* refuses with, or ""."""
    from ..mcp.decorators import MCPError

    try:
        check()
    except MCPError as exc:
        return str(exc)
    return ""


def members(scene, objects, group: Group) -> list:
    """Why add_objects_to_group would not take each of *objects*, "" for one it
    takes."""
    from ..core.utils import accepts_object_type
    from ..mcp.handlers.group import _assignment_refusal, _check_selectable

    # One question for them all, which lists the view layer once; one each only
    # where that refuses, to say which object it is.
    unselectable = objects and refusal(lambda: _check_selectable(objects))

    def one(obj):
        if not accepts_object_type(obj, group.object_type):
            return f"object '{obj.name}' has type {obj.type!r}, which a {group.object_type} group does not take"
        return _assignment_refusal(obj, group) or (
            refusal(lambda: _check_selectable([obj])) if unselectable else "")
    return [one(obj) for obj in objects]


def _velocity(group, assigned, name, item):
    from ..mcp.decorators import get_handler_registry
    from ..mcp.handlers.object_ops import _velocity_fields

    func = get_handler_registry()["add_velocity_keyframe"]["func"]
    bound = inspect.signature(getattr(func, "_original_func", func)).bind(
        group_uuid="", object_name=name, **item["values"])
    bound.apply_defaults()
    given = dict(bound.arguments)
    del given["group_uuid"]
    _velocity_fields(group, **given)


def _window(group, assigned, name, item):
    from ..mcp.handlers.object_ops import _require_motion_group

    _require_motion_group(group, "collision window")


def _padlock_refusal(group, assigned, name, item):
    from ..mcp.handlers.object_ops import _object_locks_updates

    _object_locks_updates(group, assigned, group.label, **item["values"])


def _hinge(group, assigned, name, item):
    from ..mcp.handlers.object_ops import _check_pdrd_hinge

    _check_pdrd_hinge(group, assigned, item["values"].get("enable", True), item["values"].get("pca_axis"))


def _tet(group, assigned, name, item):
    from ..mcp.handlers.object_ops import _tet_changes

    values = dict(item["values"])
    backend = values.pop("tet_backend", None)
    values.pop("clear_overrides", None)
    _tet_changes(group, assigned, group.label, backend, values, None)


def _rest_shape(group, assigned, name, item):
    from ..mcp.handlers.object_ops import _check_rest_shape

    values = item["values"]
    # A value the node leaves out is the object's own.
    own = {k: getattr(assigned, k) if values.get(k) is None else values[k]
           for k in ("pattern_uv_map", "pattern_scale")}
    _check_rest_shape(group, group.label, name, values["source"], **own)


def _grainline(group, assigned, name, item):
    from ..mcp.handlers.object_ops import _check_grain

    _check_grain(group, group.label, name, item["values"]["angle"])


def _fold_lines(group, assigned, name, item):
    from ..mcp.handlers.seam import _check_fold_lines

    _check_fold_lines(group, name, **item["values"])


def _require_shell(group, what):
    from ..mcp.decorators import MCPError

    if group.object_type != "SHELL":
        raise MCPError(f"{what} act only in a SHELL group, and {group.label} is {group.object_type}")


def _stitch_line(group, assigned, name, item):
    from ..mcp.handlers.stitch_lines import check_stitch_line

    _require_shell(group, "stitch lines")
    check_stitch_line(name, **item["values"])


def _rest_angle_map(group, assigned, name, item):
    from ..mcp.handlers.angle_maps import check_rest_angle_map

    _require_shell(group, "rest angle maps")
    check_rest_angle_map(name, **item["values"])


def _bend_reference(group, assigned, name, item):
    from ..core import utils
    from ..mcp.decorators import MCPError
    from ..mcp.handlers.object_ops import _require_reference_group

    _require_reference_group(group, group.label, name, "a reference")
    obj = bpy.data.objects.get(name)
    source, chosen = item["source"], item["values"].get("name", "")
    if source == "SHAPE_KEY_MIX":
        ok, message = utils.validate_bend_shape_key_mix(obj)
    elif source == "SHAPE_KEY":
        ok, message = utils.validate_bend_shape_key(obj, chosen)
    elif chosen:
        ok, message = utils.validate_bend_reference(obj, bpy.data.objects.get(chosen), bpy.context, group.object_type)
    else:
        return  # An empty name clears the reference.
    if not ok:
        raise MCPError(message)


_OF_KIND = {
    "velocity": _velocity, "collision_window": _window, "object_locks": _padlock_refusal, "hinge": _hinge,
    "tetrahedralizer": _tet, "rest_shape": _rest_shape, "grainline": _grainline, "fold_lines": _fold_lines,
    "stitch_line": _stitch_line, "rest_angle_map": _rest_angle_map, "bend_reference": _bend_reference,
}


def setting(state, object_type: str, group_name: str, name: str, kind: str, items: list) -> tuple:
    """``(node, message)`` of what writing *items*, the settings of one *kind*
    of the object *name*, would be refused for, or None."""
    group, assigned = Group(object_type, group_name), _NewAssigned()
    if kind == "static_operation":
        from ..mcp.handlers.object_ops import _check_new_static_op

        for item in items:
            if message := refusal(lambda item=item: _check_new_static_op(
                    name, item["op_type"], item["values"], state)):
                return item["node"], message
        return None
    check = _OF_KIND.get(kind)
    if check is None:
        return None
    if kind not in ("velocity", "collision_window", "fold_lines", "stitch_line", "rest_angle_map"):
        # These kinds hold one value each: the nodes' values together, as written.
        merged: dict = {}
        for item in items:
            merged.update(item["values"])
        items = [{**items[-1], "values": merged}]
        if not merged and kind in MAY_SAY_NOTHING:
            return None
    for item in items:
        if message := refusal(lambda item=item: check(group, assigned, name, item)):
            return item["node"], message
    return None


def pin_operations(state, object_type: str, identifier: str, vertex_group: str,
                   held: set, operations: list) -> str:
    """Why add_pin_operation would refuse one of a pin's *operations*, added to
    a pin that keeps operations of the types in *held*."""
    from ..mcp.handlers.object_ops import _check_new_pin_op

    group, held = Group(object_type), set(held)
    for operation in operations:
        fields = {k: v for k, v in operation.items() if k != "op_type"}
        if message := refusal(lambda fields=fields, op_type=operation["op_type"]: _check_new_pin_op(
                group, identifier, vertex_group, held, op_type, fields, state)):
            return message
        held.add(operation["op_type"])
    return ""


class _NewPin:
    """A pin with every setting unset, as an Apply writes onto it."""

    def __init__(self):
        from ..ui.state_types import PinVertexGroupItem

        self.bl_rna = PinVertexGroupItem.bl_rna
        self.__dict__.update(rna_defaults(PinVertexGroupItem.bl_rna))


def pin_settings(object_type: str, group_name: str, object_name: str, vertex_group: str,
                 values: dict, trackable, following) -> str:
    """Why set_pin_settings would refuse *values* on a pin. *trackable* answers
    whether it covers every vertex and whether it holds a captured deformation,
    *following* why it cannot follow the surface it is given."""
    from ..mcp.decorators import MCPError
    from ..mcp.handlers.object_ops import (
        _pin_setting_updates, _require_tracking_group, _require_trackable_pin)

    group = Group(object_type, group_name)

    def tracking():
        _require_tracking_group(group, group.label)
        _require_trackable_pin(object_name, vertex_group, *trackable())

    def followed(name):
        if why := following(group, name):
            raise MCPError(why)

    return refusal(lambda: _pin_setting_updates(group, group.label, _NewPin(), values, tracking, followed))


def scene_settings(scene, state, parameters: dict, has_shell: bool, cleared: set) -> str:
    """Why set_scene_parameters would refuse *parameters*. *cleared* names the
    settings whose keyframes the plan removes before it writes them."""
    from ..core.encoder.scene_anim import keyed_write_refusal
    from ..mcp.handlers.remote import _refuse_frames_past_the_timeline, _refuse_greyed_scene_fields

    given = {"gravity_3d" if n == "gravity" else n: v for n, v in parameters.items()}
    if given.get("schwarz_levels") is not None:
        given["schwarz_levels"] = f"LEVEL_{given['schwarz_levels']}"
    if given.get("precond") is not None:
        given["precond"] = given["precond"].upper()
    if found := keyed_write_refusal(scene, set(given) - cleared):
        return found
    return refusal(lambda: _refuse_greyed_scene_fields(scene, state, given, has_shell)) or refusal(
        lambda: _refuse_frames_past_the_timeline(
            scene, state, given.get("frame_count"), given.get("frame_start"), given.get("use_scene_frame_start")))


def _values(state, setting: str, label: str, value) -> str:
    from ..mcp.rna_bindings import value_refusal

    prop = state.bl_rna.properties["gravity_3d" if setting == "gravity" else setting]
    return value_refusal(prop, label, value) or ""


def scene_keys(state, name: str, keys: list, switched) -> str:
    """Why set_scene_keyframe would refuse the ``[frame, value]`` *keys* of the
    setting *name*. *switched* gives a switch by name as Apply leaves it."""
    if found := setting_not_in_use(REPLACEABLE_SETTINGS.get(name, ""), switched):
        return found
    for frame, value in keys:
        if found := _values(state, name, name, value):
            return f"the keyframe at frame {frame}: {found}"
    return ""


def dynamic(state, kind: str, keys: list, start: int, switched) -> str:
    """Why add_dynamic_param and add_dynamic_param_keyframe would refuse *keys*.
    The first key is written at the starting frame *start*."""
    from ..core.scene_schedule import PARAM_FIELDS

    if found := setting_not_in_use(kind, switched):
        return found
    for at, row in enumerate(keys):
        frame = row["frame"] if at else start
        if at and frame <= start:
            return (f"the keyframe at frame {frame} of {kind} is not after the starting "
                    f"frame {start}, where its first key goes")
        for prop, field in PARAM_FIELDS[kind]:
            if field in row and (found := _values(state, prop, field, row[field])):
                return f"the keyframe at frame {frame}: {found}"
    return ""


class _NewCollider:
    """A collider as add_invisible_wall or add_invisible_sphere makes it."""

    def __init__(self, kind: str):
        from ..ui.state_types import InvisibleColliderItem

        self.bl_rna = InvisibleColliderItem.bl_rna
        self.__dict__.update(rna_defaults(InvisibleColliderItem.bl_rna))
        self.collider_type = kind


def collider(kind: str, values: dict) -> str:
    """Why set_collider_properties would refuse *values* on a new collider."""
    from ..mcp.handlers.dyn_params import _check_collider_fields, refuse_unreadable_name

    taken = inspect.signature(_check_collider_fields).parameters

    def check():
        if values.get("name") is not None:
            refuse_unreadable_name("name", values["name"])
        _check_collider_fields(_NewCollider(kind), **{n: v for n, v in values.items() if n in taken})

    return refusal(check)


def force_field(state, values: dict) -> str:
    """Why set_force_field_settings would refuse *values*."""
    from ..mcp.handlers.force_field import _checked_settings

    return refusal(lambda: _checked_settings(state, **values))


def tailoring(tool: str, values: dict) -> str:
    """Why the tool a seam, tack or tailoring node calls would refuse its
    *values*, whatever the pieces hold."""
    from ..mcp.handlers import seam

    check = {"sew_seam": seam._check_seam_values, "tack": seam._check_tack_values,
             "fasten": seam._check_fasten_values, "add_finished_view": seam._check_view_values,
             "topstitch": seam._check_thread_material, "bar_tack": seam._check_thread_material,
             "buttonhole": seam._check_thread_material}.get(tool)
    if check is None:
        return ""
    taken = inspect.signature(check).parameters
    return refusal(lambda: check(**{k: v for k, v in values.items() if k in taken}))


def flow_view(state, values: dict) -> str:
    """Why set_flow_view_settings would refuse a setting of *values* that is
    not shown."""
    from ..mcp.handlers.flow_view import _refuse_hidden

    return refusal(lambda: _refuse_hidden(state, values))


def fluid_settings(sim, defaults: dict, values: dict) -> str:
    """Why set_fluid_sim would refuse a setting of *values* that is not shown.
    *sim* is None for a simulator the graph adds, which holds *defaults*."""
    from ..mcp.handlers._helpers import holds
    from ..mcp.handlers.fluid_sim import hidden_settings

    cell_from = values.get("cell_from", defaults["cell_from"])
    for name in hidden_settings(cell_from):
        if name not in values:
            continue
        if not (holds(sim, name, values[name]) if sim is not None else values[name] == defaults[name]):
            return (f"{name} is not shown while cell_from is {cell_from}; "
                    "remove the input or change Cell From")
    return ""


def fluid_sim(scene, item: dict, grouped: set, leaving: set) -> str:
    """Why a fluid simulator of the graph could not be made. *grouped* names
    the objects of the graph's groups, *leaving* the UUIDs of those that a step
    takes out of a group before."""
    from ..core.display_names import name_text_refusal
    from ..core.fluid_sim import surface_problem
    from ..core.uuid_registry import get_object_uuid
    from ..models.fluid_sims import object_problem

    if why := name_text_refusal(iface_("The simulator name"), item["name"]):
        return why
    for row in item["emitters"]:
        name = row["object"]
        obj = scene.objects.get(name)
        if name in grouped:
            return f"'{name}' is in a group of the graph, and a group's object blows no air"
        why = "" if get_object_uuid(obj) in leaving else object_problem(scene, obj)
        if why := why or surface_problem(obj):
            return f"'{name}' cannot be an emitter: {why}"
    return ""


def wind(state, parameters: dict, keys: list) -> str:
    """Why the wind of the scene's *parameters*, or of a WIND keyframe in
    *keys*, would be refused."""
    if {"wind_direction", "wind_strength"} & parameters.keys():
        found = wind_refusal("The scene's wind", parameters.get("wind_direction", state.wind_direction),
                             parameters.get("wind_strength", state.wind_strength))
        if found:
            return found
    for row in keys:
        found = wind_refusal(f"The wind keyframe at frame {row['frame']}",
                             row.get("wind_direction", state.wind_direction),
                             row.get("wind_strength", state.wind_strength))
        if found:
            return found
    return ""
