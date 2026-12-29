# File: mcp/rna_bindings.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Which tool arguments carry the value of which add-on property.

Most of the add-on's settings reach MCP as a named argument of a tool, and the
argument takes exactly the values its property holds: ``set_pin_settings``'s
``pull_strength`` is written into ``PinVertexGroupItem.pull_strength``,
``set_scene_parameters``'s ``step_size`` into ``State.step_size``. The table
below records that correspondence, and three things are derived from it rather
than restated beside each handler:

- ``tools/list`` states the property's own limits in the argument's schema:
  ``minimum`` and ``maximum`` for a number, the offered identifiers as
  ``enum`` for an enum, and ``minItems`` / ``maxItems`` for a vector.
- A call carrying a number outside those limits is refused by name before the
  handler runs. Blender stores the nearest limit for a write past one and says
  nothing, so without the refusal the tool would report success for a value
  the property never held.
- The rig's ``bl_mcp_property_coverage`` reads the table to decide which
  properties have an MCP route, so a property added to a panel without one
  fails that scenario instead of going unnoticed.

The limits are read off the property when they are asked for, so a range
changed in the property definition changes the schema and the refusal with
it. Nothing here imports Blender until it is used, which keeps
``mcp.decorators`` (which calls ``check_arguments``) loadable on a plain
interpreter.
"""

import functools
import inspect
import math
import struct

from ..core.gpu_devices import MAX_DEVICE_INDEX
from ..core.limits import (
    MAX_MAP_VALUES,
    MAX_SAMPLE_ROWS,
    MAX_TIMELINE_FRAME,
    MAX_VERTEX_ROWS,
)

# Tool name -> (RNA struct, {argument: property, or None}).
#
# An argument whose name is a property of the struct binds to that property.
# The map renames an argument whose property is spelled differently, and None
# keeps a same-named argument UNBOUND because its value is translated before it
# is stored (an integer standing for an enum identifier, say), so the
# property's own limits do not describe it. Arguments that name no property of
# the struct (a group uuid, an index) bind to nothing.
#
# The struct is the class name of one of the add-on's registered
# PropertyGroups, or "bpy.types.<Name>" for one of Blender's own.
TOOL_PROPERTY_BINDINGS: dict[str, tuple[str, dict[str, str | None]]] = {
    "set_scene_parameters": (
        "State",
        {
            "gravity": "gravity_3d",
            # An integer, 1 or 2, stored as the identifier LEVEL_1 / LEVEL_2.
            "schwarz_levels": None,
        },
    ),
    "set_force_field_settings": (
        "State",
        {
            "visualize": "force_field_visualize",
            "preview_resolution": "force_field_preview_resolution",
        },
    ),
    "set_fluid_sim": ("FluidSimItem", {}),
    "set_fluid_emitter": ("FluidEmitterItem", {}),
    "set_visualization_settings": ("State", {}),
    "set_flow_view_settings": (
        "State",
        {
            "show": "flow_view_show",
            "kind": "flow_view_kind",
            "quantity": "flow_view_quantity",
            "axis": "flow_view_axis",
            "position": "flow_view_position",
            "density": "flow_view_density",
            "opacity": "flow_view_opacity",
            "auto_range": "flow_view_auto_range",
            "largest_value": "flow_view_top",
            "show_grid": "fluid_grid_show",
            "tracer_release": "flow_tracer_release",
            "tracer_object": "flow_tracer_object",
            "tracer_steady": "flow_tracer_steady",
            "tracer_frame": "flow_tracer_frame",
            "tracer_count": "flow_tracer_count",
            "tracer_life": "flow_tracer_life",
            "tracer_trail": "flow_tracer_trail",
        },
    ),
    "set_viewport_preview": (
        "ObjectGroup",
        {
            "velocity": "preview_velocity",
            "lock_translation": "preview_lock_translation",
            "pdrd_hinge": "pdrd_hinge_visualize",
            "pin_size": "pin_overlay_size",
        },
    ),
    # bevel_depth has no limits on the property; the tool's own range is in
    # ARGUMENT_BOUNDS and the handler.
    "create_curve": (
        "bpy.types.Curve",
        {"name": None, "dimensions": None, "bevel_depth": None},
    ),
    "resolve_intersections": (
        "State",
        {
            "max_iterations": "intersection_fix_iterations",
            "clearance": "intersection_fix_clearance",
        },
    ),
    "resolve_all_intersections": (
        "State",
        {
            "max_iterations": "intersection_fix_iterations",
            "clearance": "intersection_fix_clearance",
        },
    ),
    "set_pin_settings": ("PinVertexGroupItem", {}),
    # The enum also holds EMBEDDED_MOVE, which only a capture creates and
    # this tool refuses, so its identifiers do not describe the argument.
    "add_pin_operation": ("PinOperation", {"op_type": None}),
    "set_pin_operation": ("PinOperation", {}),
    "add_static_op": ("StaticOpItem", {}),
    "set_static_op": ("StaticOpItem", {}),
    "add_invisible_sphere": ("InvisibleColliderItem", {}),
    "set_collider_properties": ("InvisibleColliderItem", {}),
    "add_collider_keyframe": ("InvisibleColliderKeyframe", {}),
    "add_dynamic_param_keyframe": (
        "DynParamKeyframe",
        {
            "gravity": "gravity_value",
            "wind_direction": "wind_direction_value",
            "wind_strength": "wind_strength_value",
            "value": "scalar_value",
        },
    ),
    "add_velocity_keyframe": (
        "VelocityKeyframe",
        # An integer is accepted as shorthand for an axis identifier.
        {"angular_axis": None},
    ),
    "set_velocity_keyframe": ("VelocityKeyframe", {"angular_axis": None}),
    "add_collision_window": ("CollisionWindowEntry", {}),
    "set_collision_window": ("CollisionWindowEntry", {}),
    "set_object_locks": ("AssignedObject", {}),
    "set_object_included": ("AssignedObject", {}),
    "set_object_refine_in_passes": ("AssignedObject", {}),
    "set_rest_shape_source": ("AssignedObject", {}),
    "set_pdrd_hinge": (
        "AssignedObject",
        {
            "enable": "pdrd_hinge_enable",
            # An integer 0, 1 or 2, stored as the identifier "0", "1" or "2".
        },
    ),
    "set_object_tet_settings": ("AssignedObject", {}),
    "set_merge_pair_properties": ("MergePairItem", {}),
    # The enum keeps "pressure" reserved, which no map may take, and each
    # group type takes its own subset, which the tool checks and names.
    "add_material_map": ("MaterialMapItem", {"parameter": None}),
    "set_material_map": ("MaterialMapItem", {"parameter": None}),
    "add_material_map_sample": ("MaterialMapSample", {}),
    "add_rest_angle_map": ("RestAngleMapItem", {}),
    "set_rest_angle_map": ("RestAngleMapItem", {}),
    "key_rest_angle_map": ("RestAngleMapItem", {}),
    "refine_shells": ("State", {"max_increase": "run_max_increase"}),
    "run_simulation": ("State", {"passes": "run_passes", "max_increase": "run_max_increase"}),
    "set_use_collision_windows": (
        "ObjectGroup", {"enable": "use_collision_windows"},
    ),
    "set_group_overlay_color": (
        "ObjectGroup", {"show": "show_overlay_color"},
    ),
    "rename_group": ("ObjectGroup", {}),
    "set_group_type": ("ObjectGroup", {"type": "object_type"}),
    "list_material_presets": ("ObjectGroup", {}),
    "create_group": ("ObjectGroup", {"type": "object_type"}),
    "connect_ssh": (
        "SSHState", {"remote_path": "ssh_remote_path"},
    ),
    "connect_docker": (
        "SSHState", {"path": "docker_path", "port": "docker_port"},
    ),
    "connect_linux_native": (
        "SSHState",
        {
            "path": "linux_native_path",
            "port": "docker_port",
            # "" keeps the stored backend, which no identifier of it names.
            "gpu_backend": None,
        },
    ),
    "connect_win_native": (
        "SSHState",
        {"path": "win_native_path", "port": "docker_port", "gpu_backend": None},
    ),
    "connect_mac_native": (
        "SSHState", {"path": "mac_native_path", "port": "docker_port"},
    ),
    "set_console_max_lines": ("State", {}),
    "add_merge_pair": ("MergePairItem", {}),
    "add_dynamic_param": ("DynParamItem", {}),
    "remove_dynamic_param": ("DynParamItem", {}),
    "execute_server_command": ("State", {}),
    "execute_shell_command": ("State", {}),
    "debug_data_send": ("State", {"data_size_mb": "data_size"}),
    "set_console_log_path": ("State", {}),
}

# Arguments whose value lands in a property Blender itself or one of the
# add-on's operators declares: "type:<bpy.types name>" or
# "operator:<module>.<name>". Blender clamps those writes as silently, so the
# schema states their limits and a call past one is refused the same way.
TOOL_NATIVE_BINDINGS: dict[str, tuple[str, dict[str, str | None]]] = {
    "create_curve": ("type:Curve", {}),
    "convert_to_particle_mesh": (
        "operator:ppf.convert_to_particle_mesh", {"rng_seed": "rng"},
    ),
    "scan_meshes": ("operator:object.scan_mesh_defects", {}),
    "merge_by_distance": ("operator:object.merge_by_distance", {}),
    "dissolve_degenerate_faces": ("operator:object.dissolve_degenerate", {}),
}

# Properties reached over MCP other than as an argument carrying their value:
# a collection whose rows tools add, list and remove, a reference written by
# name or uuid, a value a tool translates from its argument, or a setting a
# whole-surface tool owns. (RNA struct, property) -> the tool, or
# "tool.argument", that reaches it. bl_mcp_property_coverage holds every entry
# to a tool, and argument, that tools/list carries.
PROPERTY_ROUTES: dict[tuple[str, str], str] = {
    # ----- scene state
    ("State", "schwarz_levels"): "set_scene_parameters.schwarz_levels",
    ("State", "force_field_collection"): "set_force_field_settings.collection",
    ("State", "force_field_script"): "set_force_field_settings.script_text",
    ("State", "force_field_targets"): "set_force_field_targets.source",
    ("State", "force_field_script_all"): "set_force_field_targets.group_uuids",
    ("State", "force_field_script_groups"): "set_force_field_targets.group_uuids",
    ("State", "intersection_fix_selected_only"): "resolve_intersections.object_names",
    ("State", "scene_profile_path"): "load_profile.path",
    ("State", "scene_profile_selection"): "load_profile.name",
    ("State", "save_checkpoint_frames"): "set_save_checkpoint_frames.frames",
    ("SaveCheckpointFrameItem", "frame"): "set_save_checkpoint_frames.frames",
    ("State", "checkpoint_frames"): "list_checkpoint_frames",
    ("CheckpointFrameItem", "frame"): "resume_simulation_from.frame",
    ("State", "merge_pairs"): "list_merge_pairs",
    ("State", "fluid_sims"): "list_fluid_sims",
    ("FluidSimItem", "emitters"): "list_fluid_sims",
    ("FluidEmitterItem", "name"): "set_fluid_emitter.object_name",
    ("State", "tacks"): "list_tacks",
    ("TackItem", "name"): "tack.name",
    ("TackItem", "object_a"): "tack.object_a",
    ("TackItem", "object_b"): "tack.object_b",
    ("TackItem", "point_a"): "tack.at_a",
    ("TackItem", "point_b"): "tack.at_b",
    ("TackItem", "radius"): "tack.radius",
    ("TackItem", "distance"): "tack.distance",
    ("TackItem", "strength"): "tack.strength",
    ("State", "finished_smoothness"): "add_finished_view.smoothness",
    ("State", "finished_thickness"): "add_finished_view.thickness",
    ("State", "finished_seam_lines"): "add_finished_view.seam_lines",
    ("State", "finished_lining"): "add_finished_view.lining",
    ("State", "finished_facing"): "add_finished_view.facing",
    ("State", "finished_edge"): "add_finished_view.edge",
    ("State", "finished_handmade"): "add_finished_view.handmade",
    ("State", "finished_stitch_dents"): "add_finished_view.stitch_dents",
    ("State", "finished_wear"): "add_finished_view.wear",
    ("State", "finished_fuzz"): "add_finished_view.fuzz",
    ("TailorPiece", "plies"): "add_finished_view.plies",
    ("FinishedLook", "smoothness"): "add_finished_view.smoothness",
    ("FinishedLook", "thickness"): "add_finished_view.thickness",
    ("FinishedLook", "seam_lines"): "add_finished_view.seam_lines",
    ("FinishedLook", "lining"): "add_finished_view.lining",
    ("FinishedLook", "facing"): "add_finished_view.facing",
    ("FinishedLook", "edge"): "add_finished_view.edge",
    ("FinishedLook", "handmade"): "add_finished_view.handmade",
    ("FinishedLook", "stitch_dents"): "add_finished_view.stitch_dents",
    ("FinishedLook", "wear"): "add_finished_view.wear",
    ("FinishedLook", "fuzz"): "add_finished_view.fuzz",
    ("State", "dyn_params"): "list_dynamic_params",
    ("State", "invisible_colliders"): "list_invisible_colliders",
    ("State", "snap_object_a"): "snap_to_vertices.object_a",
    ("State", "snap_object_b"): "snap_to_vertices.object_b",
    # ----- viewport previews
    ("PinVertexGroupItem", "show_overlay"): "set_viewport_preview.show",
    ("PinOperation", "show_overlay"): "set_viewport_preview.show",
    ("PinOperation", "show_vertex_spin"): "set_viewport_preview.show_center",
    ("PinOperation", "show_max_towards_spin"): "set_viewport_preview.show_center",
    ("PinOperation", "show_vertex_scale"): "set_viewport_preview.show_center",
    ("PinOperation", "show_max_towards_scale"): "set_viewport_preview.show_center",
    ("StaticOpItem", "show_overlay"): "set_viewport_preview.show",
    ("InvisibleColliderItem", "show_preview"): "set_viewport_preview.show",
    # ----- dynamics groups
    ("ObjectGroup", "color"): "set_group_overlay_color.r",
    ("ObjectGroup", "assigned_objects"): "add_objects_to_group.object_names",
    ("ObjectGroup", "pin_vertex_groups"): "add_pin_vertex_group",
    ("ObjectGroup", "material_maps"): "add_material_map",
    ("ObjectGroup", "material_profile_path"): "load_profile.path",
    ("ObjectGroup", "material_profile_selection"): "load_profile.name",
    ("ObjectGroup", "pin_profile_path"): "load_profile.path",
    ("ObjectGroup", "pin_profile_selection"): "load_profile.name",
    ("ObjectGroup", "material_preset_selection"): "apply_material_preset.preset_name",
    ("ObjectGroup", "active"): "create_group",
    ("ObjectGroup", "allow_self_intersection_objects"):
        "set_intersection_allowance_objects.object_names",
    ("ObjectGroup", "allow_inter_object_intersection_objects"):
        "set_intersection_allowance_objects.object_names",
    ("ObjectGroup", "allow_inter_group_intersection_objects"):
        "set_intersection_allowance_objects.object_names",
    ("ObjectGroup", "allow_existing_intersection_objects"):
        "set_intersection_allowance_objects.object_names",
    ("IntersectionAllowanceObject", "name"):
        "set_intersection_allowance_objects.object_names",
    ("IntersectionAllowanceObject", "uuid"):
        "set_intersection_allowance_objects.object_names",
    # ----- objects of a group
    ("AssignedObject", "name"): "add_objects_to_group.object_names",
    ("AssignedObject", "uuid"): "add_objects_to_group.object_names",
    ("AssignedObject", "pdrd_hinge_axis"): "set_pdrd_hinge.pca_axis",
    ("AssignedObject", "velocity_keyframes"): "add_velocity_keyframe",
    ("AssignedObject", "collision_windows"): "add_collision_window",
    ("AssignedObject", "static_ops"): "add_static_op",
    ("AssignedObject", "bend_ref_source"): "set_bend_reference_shape_key_mix",
    ("AssignedObject", "rest_shape_source"): "set_rest_shape_source.source",
    ("AssignedObject", "grain_angle"): "set_grain_angle.angle",
    ("AssignedObject", "bend_ref_uuid"): "set_bend_reference.reference_object_name",
    ("AssignedObject", "bend_ref_name"): "set_bend_reference.reference_object_name",
    ("AssignedObject", "bend_ref_shape_key"): "set_bend_reference_shape_key.shape_key_name",
    # Each override flag is set by writing its value and cleared by name.
    ("AssignedObject", "ftetwild_override_edge_length_fac"):
        "set_object_tet_settings.clear_overrides",
    ("AssignedObject", "ftetwild_override_epsilon"):
        "set_object_tet_settings.clear_overrides",
    ("AssignedObject", "ftetwild_override_stop_energy"):
        "set_object_tet_settings.clear_overrides",
    ("AssignedObject", "ftetwild_override_num_opt_iter"):
        "set_object_tet_settings.clear_overrides",
    ("AssignedObject", "ftetwild_override_optimize"):
        "set_object_tet_settings.clear_overrides",
    ("AssignedObject", "ftetwild_override_simplify"):
        "set_object_tet_settings.clear_overrides",
    ("AssignedObject", "ftetwild_override_coarsen"):
        "set_object_tet_settings.clear_overrides",
    ("AssignedObject", "tetgen_override_min_ratio"):
        "set_object_tet_settings.clear_overrides",
    ("AssignedObject", "tetgen_override_max_volume"):
        "set_object_tet_settings.clear_overrides",
    ("VelocityKeyframe", "angular_axis"): "add_velocity_keyframe.angular_axis",
    # ----- pins
    ("PinVertexGroupItem", "name"): "rename_pin_vertex_group.new_name",
    ("PinVertexGroupItem", "operations"): "add_pin_operation",
    ("PinVertexGroupItem", "follow_uuid"): "set_pin_settings.follow_surface",
    ("PinVertexGroupItem", "follow_name"): "set_pin_settings.follow_surface",
    ("PinOperation", "op_type"): "add_pin_operation.op_type",
    ("MaterialMapItem", "parameter"): "add_material_map.parameter",
    # A stitch line's defaults are its preset's, not the row's.
    ("StitchLineItem", "name"): "add_stitch_line.name",
    ("StitchLineItem", "stretch"): "add_stitch_line.stretch",
    ("StitchLineItem", "bend"): "add_stitch_line.bend",
    ("StitchLineItem", "shorten"): "add_stitch_line.shorten",
    ("StitchLineItem", "color"): "add_stitch_line.color",
    # ----- scene lists
    ("InvisibleColliderItem", "collider_type"): "add_invisible_wall",
    ("InvisibleColliderItem", "keyframes"): "add_collider_keyframe",
    ("DynParamItem", "keyframes"): "add_dynamic_param_keyframe",
    ("MaterialMapItem", "samples"): "add_material_map_sample",
    ("ForceFieldTarget", "apply_all"): "set_force_field_targets.group_uuids",
    ("ForceFieldTarget", "groups"): "set_force_field_targets.group_uuids",
    ("ForceFieldGroupRef", "uuid"): "set_force_field_targets.group_uuids",
    # ----- connection
    ("SSHState", "solver_gpu"): "set_solver_gpu.uuid",
    ("SSHState", "solver_gpu_index"): "set_solver_gpu.index",
    ("SSHState", "solver_gpu_uuid"): "set_solver_gpu.uuid",
    ("SSHState", "profile_path"): "load_profile.path",
    ("SSHState", "profile_selection"): "load_profile.name",
}

# The extremes a property reports when it was registered with no bound of
# its own. A schema stating them would read as a limit the property sets.
_UNBOUNDED_INT = (-(2 ** 31), 2 ** 31 - 1)
_FLT_MAX = struct.unpack("f", struct.pack("I", 0x7F7FFFFF))[0]


# The add-on's top-level package, whichever name Blender loaded it under.
_ADDON_PACKAGE = __name__.rsplit(".", 2)[0]


def _rna_struct(name: str):
    """The RNA of the add-on's registered PropertyGroup class *name*.

    A PropertyGroup is not reachable as ``bpy.types.<name>``, so the class is
    found among the registered subclasses defined in this add-on, which also
    keeps a same-named group of another add-on, or a class a reload left
    behind unregistered, from answering.
    """
    import bpy  # pyright: ignore

    if name.startswith("bpy.types."):
        return getattr(bpy.types, name.removeprefix("bpy.types.")).bl_rna
    pending = list(bpy.types.PropertyGroup.__subclasses__())
    while pending:
        cls = pending.pop()
        pending.extend(cls.__subclasses__())
        if (
            cls.__name__ == name
            and cls.__module__.startswith(_ADDON_PACKAGE + ".")
            and getattr(cls, "is_registered", False)
        ):
            return cls.bl_rna
    raise LookupError(f"the add-on registers no PropertyGroup named {name!r}")


def _native_struct(name: str):
    """The RNA a ``TOOL_NATIVE_BINDINGS`` entry names."""
    import bpy  # pyright: ignore

    kind, _, target = name.partition(":")
    if kind == "type":
        return getattr(bpy.types, target).bl_rna
    module, _, function = target.partition(".")
    return getattr(getattr(bpy.ops, module), function).get_rna_type()


@functools.lru_cache(maxsize=None)
def _parameter_names(func) -> tuple:
    """The argument names of *func*, read once: a reader that binds every pin
    of a group asked for the signature once per pin."""
    return tuple(inspect.signature(func).parameters)


def tool_bindings(tool_name: str, func) -> dict:
    """``{argument: RNA property}`` for every bound argument of a tool.

    Empty for a tool the table does not name. *func* is the handler itself,
    whose signature gives the arguments.
    """
    if tool_name in TOOL_PROPERTY_BINDINGS:
        struct_name, renamed = TOOL_PROPERTY_BINDINGS[tool_name]
        properties = _rna_struct(struct_name).properties
    elif tool_name in TOOL_NATIVE_BINDINGS:
        struct_name, renamed = TOOL_NATIVE_BINDINGS[tool_name]
        properties = _native_struct(struct_name).properties
    else:
        return {}
    bound = {}
    for name in _parameter_names(func):
        target = renamed.get(name, name)
        if target is None:
            continue
        prop = properties.get(target)
        if prop is not None:
            bound[name] = prop
    return bound


def json_value(owner, prop):
    """*owner*'s value of *prop*, as JSON carries it."""
    value = getattr(owner, prop.identifier)
    if prop.type in ("FLOAT", "INT", "BOOLEAN") and prop.array_length:
        cast = {"FLOAT": float32_decimal, "INT": int, "BOOLEAN": bool}[prop.type]
        return [cast(v) for v in value]
    if prop.type == "FLOAT":
        return float32_decimal(float(value))
    if prop.type == "INT":
        return int(value)
    if prop.type == "BOOLEAN":
        return bool(value)
    return str(value)


def written_values(tool_name: str, owner) -> dict:
    """``{argument: value}`` *owner* holds for every argument *tool_name* binds.

    A reader built on this reports every setting its writer takes, under the
    name the writer takes it by, so an argument added to the writer is read
    back without anyone extending the reader.
    """
    from .decorators import get_handler_registry

    info = get_handler_registry()[tool_name]
    func = getattr(info["func"], "_original_func", info["func"])
    return {
        argument: json_value(owner, prop)
        for argument, prop in tool_bindings(tool_name, func).items()
    }


from ..core.float_text import decimal_floats, float32_decimal  # noqa: F401


def _bounds(prop) -> tuple:
    """``(minimum, maximum)`` a numeric property enforces, None where it sets none."""
    low, high = prop.hard_min, prop.hard_max
    if prop.type == "INT":
        return (
            None if low <= _UNBOUNDED_INT[0] else int(low),
            None if high >= _UNBOUNDED_INT[1] else int(high),
        )
    return (
        None if low <= -_FLT_MAX else float32_decimal(low),
        None if high >= _FLT_MAX else float32_decimal(high),
    )


def offered_enum_identifiers(prop) -> list:
    """The identifiers an enum property offers as a choice.

    An item whose UI name is empty is not one of them: the add-on registers a
    withdrawn identifier that way, so a `.blend` holding it still loads, and
    an empty name is what keeps it out of the panel's picker.
    """
    return [item.identifier for item in prop.enum_items if item.name]


# What a float property's number is counted in, by its RNA unit. Blender
# shows a ROTATION property in degrees and stores it in radians, so a caller
# reading only the stored number needs the word.
_UNIT_WORDS = {
    "ROTATION": "radians",
    "LENGTH": "scene units",
    "TIME": "seconds",
    "MASS": "kilograms",
    "VELOCITY": "scene units per second",
    "ACCELERATION": "scene units per second squared",
}


def unit_of(prop) -> str | None:
    """The unit a float property's stored number is in, or None for a plain one."""
    if prop.type != "FLOAT":
        return None
    word = _UNIT_WORDS.get(prop.unit)
    if word is not None:
        return word
    if prop.subtype == "PERCENTAGE":
        return "percent"
    return None


def property_description(prop) -> str:
    """What a property means, for a caller that reads only a tool's report.

    A property registered without a description of its own carries an empty
    one, which explains nothing to a caller who has no panel in front of
    them. An enum's items each carry a description, so an enum falls back to
    those, and any property falls back to the name its panel row is labeled
    with.
    """
    if prop.description:
        return prop.description
    if prop.type == "ENUM":
        described = [
            f"{item.identifier}: {item.description}"
            for item in prop.enum_items
            if item.name and item.description
        ]
        if described:
            return f"{prop.name}. {'; '.join(described)}"
    return prop.name


def property_report(owner, prop) -> dict | None:
    """One setting as an MCP caller sees it, or None for a kind it has no rule for.

    The current value, the add-on default, the description, the unit and the
    limits all come from the property's own registration, which is also what
    a write is held to, so a caller reads the same limits a later write is
    subject to. A number reports the bounds the property enforces as it
    stores them (single precision for a float), the extreme of its number
    type where it was registered with none. An enum reports only the
    identifiers its picker offers, and says with "value_withdrawn" when the
    owner holds one it does not, loaded from a `.blend` that carries it.
    """
    value = getattr(owner, prop.identifier)
    report: dict = {
        "type": prop.type.lower(),
        "description": property_description(prop),
    }
    if prop.type == "BOOLEAN" and not prop.array_length:
        report["value"] = bool(value)
        report["default"] = bool(prop.default)
    elif prop.type == "STRING":
        report["value"] = str(value)
        report["default"] = str(prop.default)
    elif prop.type == "ENUM" and not prop.is_enum_flag:
        options = offered_enum_identifiers(prop)
        report["value"] = str(value)
        report["default"] = str(prop.default)
        report["options"] = options
        report["value_withdrawn"] = report["value"] not in options
    elif prop.type in ("FLOAT", "INT"):
        # A float property is a C float: the decimal it was written with is
        # what is reported, not the double the float widens to (0.3, not
        # 0.30000001192092896).
        cast = float32_decimal if prop.type == "FLOAT" else int
        if prop.array_length:
            report["value"] = [cast(v) for v in value]
            report["default"] = [cast(v) for v in prop.default_array]
        else:
            report["value"] = cast(value)
            report["default"] = cast(prop.default)
        report["min"] = cast(prop.hard_min)
        report["max"] = cast(prop.hard_max)
    else:
        return None
    unit = unit_of(prop)
    if unit is not None:
        report["unit"] = unit
    return report


def schema_facts(prop) -> dict:
    """What an argument's JSON schema states about the property it carries."""
    facts: dict = {}
    if prop.type in ("FLOAT", "INT"):
        low, high = _bounds(prop)
        scalar: dict = {}
        if low is not None:
            scalar["minimum"] = low
        if high is not None:
            scalar["maximum"] = high
        if prop.array_length:
            facts["minItems"] = prop.array_length
            facts["maxItems"] = prop.array_length
            if scalar:
                facts["items"] = scalar
        else:
            facts.update(scalar)
    elif prop.type == "ENUM" and not prop.is_enum_flag:
        # A dynamic enum's items depend on the scene they are asked in, so it
        # has no fixed set to state; the static ones do.
        offered = offered_enum_identifiers(prop)
        if offered:
            facts["enum"] = offered
    return facts


# The limits of arguments no property carries, which the handler enforces
# itself and the schema has to state: a list position or a picked item counts
# from 0, a colour channel runs 0 to 1. {tool: {argument: {"minimum": ...}}}.
# A limit here is only stated; ``bl_mcp_contract_audit`` sends each bound and
# one step past it, so a handler that stops enforcing the one it states, or
# a limit that changes in one place only, fails there.
_INDEX = {"minimum": 0}
_VECTOR_3 = {"minItems": 3, "maxItems": 3}
# An axis is a number 0 to 2 (the principal axes, in order) or one of seven
# identifiers, which are read in any case with spaces around them.
_ANGULAR_AXIS = {"anyOf": [
    {"type": "integer", "minimum": 0, "maximum": 2},
    {"type": "string",
     "enum": ["PC1", "PC2", "PC3", "X", "Y", "Z", "CUSTOM"]},
]}
ARGUMENT_BOUNDS: dict[str, dict[str, dict]] = {
    "add_air_nozzle": {"location": _VECTOR_3, "direction": _VECTOR_3, "speed": {"minimum": 0}},
    "aim_air_nozzle": {"point": _VECTOR_3},
    "resize_air_nozzle": {"radius": {"exclusiveMinimum": 0}, "axis": {"enum": ["X", "Y"]}},
    "add_collider_keyframe": {"index": _INDEX},
    "add_material_map_sample": {"index": _INDEX},
    "list_collider_keyframes": {"index": _INDEX},
    "move_pin_operation": {"index": _INDEX, "new_index": _INDEX},
    "move_static_op": {"index": _INDEX, "new_index": _INDEX},
    "remove_collider_keyframe": {"index": _INDEX},
    "remove_collision_window": {"index": _INDEX},
    "remove_invisible_collider": {"index": _INDEX},
    "remove_material_map": {"index": _INDEX},
    "remove_material_map_sample": {"index": _INDEX},
    "remove_pin_operation": {"index": _INDEX},
    "remove_static_op": {"index": _INDEX},
    "set_collider_properties": {"index": _INDEX},
    "add_velocity_keyframe": {"angular_axis": _ANGULAR_AXIS},
    # One entry per tool: a key written twice in this literal keeps only its
    # last value, which dropped the axis's bounds from this tool's schema.
    "set_velocity_keyframe": {"angular_axis": _ANGULAR_AXIS, "index": _INDEX},
    # A frame no property carries stops at the timeline's last, as every
    # frame property does (MAX_TIMELINE_FRAME).
    "set_group_material_keyframe": {
        "frame": {"minimum": 0, "maximum": MAX_TIMELINE_FRAME}},
    "get_object_statistics": {"frame": {"maximum": MAX_TIMELINE_FRAME}},
    "get_object_statistics_series": {
        "frame_start": {"maximum": MAX_TIMELINE_FRAME},
        "frame_end": {"maximum": MAX_TIMELINE_FRAME},
        "offset": _INDEX,
        "limit": {"minimum": 0, "maximum": MAX_SAMPLE_ROWS},
    },
    "resume_simulation_from": {"frame": {"maximum": MAX_TIMELINE_FRAME}},
    "set_collision_window": {"index": _INDEX},
    "set_current_frame": {"frame": {"minimum": -MAX_TIMELINE_FRAME,
                                    "maximum": MAX_TIMELINE_FRAME}},
    "start_from_frame": {"frame": {"minimum": -MAX_TIMELINE_FRAME,
                                   "maximum": MAX_TIMELINE_FRAME}},
    "key_rest_angle_map": {"frame": {"minimum": -MAX_TIMELINE_FRAME,
                                     "maximum": MAX_TIMELINE_FRAME}},
    "set_curve_material": {"spline_index": _INDEX},
    "set_material_map": {"index": _INDEX},
    "set_pin_operation": {"index": _INDEX},
    "set_static_op": {"index": _INDEX},
    "set_viewport_preview": {
        "operation_index": _INDEX, "static_op_index": _INDEX,
        "collider_index": _INDEX,
    },
    "get_object_vertices": {
        "offset": _INDEX,
        "limit": {"minimum": 0, "maximum": MAX_VERTEX_ROWS},
        "indices": {"items": _INDEX}},
    "capture_viewport_image": {"max_size": {"minimum": 4}},
    "get_node_maps": {
        "offset": _INDEX,
        "limit": {"minimum": 1, "maximum": MAX_MAP_VALUES},
    },
    "create_curve": {"bevel_depth": {"minimum": 0.0, "maximum": 100.0}},
    "add_curve_spline": {
        "points": {"minItems": 2, "items": {"minItems": 3, "maxItems": 3}}},
    # A vector no property carries is still exactly three numbers, which the
    # handler checks by its own length test (a wrong length is refused).
    "add_invisible_wall": {"position": _VECTOR_3, "normal": _VECTOR_3},
    "set_scene_keyframe": {
        "frame": {"minimum": 0, "maximum": MAX_TIMELINE_FRAME},
        "vector": _VECTOR_3,
    },
    # A vertex or control-point index counts from 0, so each element of the
    # list is at least 0 (its upper limit is the object's own count, which
    # only the call can know).
    "create_vertex_group": {
        "weight": {"minimum": 0.0, "maximum": 1.0},
        "indices": {"items": _INDEX},
    },
    "add_pin_vertex_group": {"indices": {"items": _INDEX}},
    # frames -> vertices -> [x, y, z]: the innermost list is a position.
    "set_pin_animation": {"positions": {"items": {"items": {
        "type": "array", "items": {"type": "number"},
        "minItems": 3, "maxItems": 3}}}},
    # Tailoring: the limits the seam handlers enforce (handlers/seam.py).
    "sew_seam": {"stride": {"minimum": 1, "maximum": 100000},
                 "ease_power": {"minimum": 1.0, "maximum": 100.0},
                 "fold_angle": {"minimum": -180.0, "maximum": 180.0},
                 "allowance_width": {"minimum": 0.0001, "maximum": 1.0},
                 "stitch_stiffness": {"minimum": 0.0}},
    "update_seam": {"index": _INDEX, "corner_degrees": {"minimum": 5.0, "maximum": 170.0},
                    "stride": {"minimum": 1, "maximum": 100000},
                    "ease_power": {"minimum": 1.0, "maximum": 100.0},
                    "fold_angle": {"minimum": -180.0, "maximum": 180.0},
                    "allowance_width": {"minimum": 0.0001, "maximum": 1.0}},
    "remove_seam": {"index": _INDEX},
    **{tool: {"stretch": {"minimum": 0.0, "maximum": 1.0e9}, "bend": {"minimum": 0.0, "maximum": 1.0e9},
              "shorten": {"minimum": 0.0, "maximum": 0.5}} for tool in ("add_stitch_line",)},
    "set_stitch_line": {"stretch": {"minimum": 0.0, "maximum": 1.0e9}, "bend": {"minimum": 0.0, "maximum": 1.0e9},
                        "shorten": {"minimum": 0.0, "maximum": 0.5},
                        "color": {"items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                                  "minItems": 3, "maxItems": 3}},
    **{tool: {"strength_keys": {"items": {"type": "array", "items": {"type": "number"},
                                          "minItems": 2, "maxItems": 2}}}
       for tool in ("add_rest_angle_map", "set_rest_angle_map")},
    "set_fold_lines": {"angle": {"minimum": -180.0, "maximum": 180.0}},
    "set_grain_angle": {"angle": {"minimum": -180.0, "maximum": 180.0}},
    "bring_pieces_together": {"index": {"minimum": -1}},
    "arrange_on": {"clearance": {"minimum": 0.0, "maximum": 0.1}},
    "add_finished_view": {"smoothness": {"minimum": 0, "maximum": 3},
                          "thickness": {"minimum": 0.0, "maximum": 1000.0},
                          "handmade": {"minimum": 0.0, "maximum": 1.0},
                          "stitch_dents": {"minimum": 0.0, "maximum": 1.0},
                          "wear": {"minimum": 0.0, "maximum": 1.0},
                          "fuzz": {"minimum": 0.0, "maximum": 1.0}},
    "fasten": {"lift": {"minimum": -1000.0, "maximum": 1000.0}, "turn": {"minimum": -360.0, "maximum": 360.0},
               "grams": {"minimum": 1e-3, "maximum": 1e4}, "tacks": {"minimum": 1, "maximum": 64},
               "stiffness": {"minimum": 1e-3, "maximum": 1e4}, "gap": {"minimum": 0.001, "maximum": 0.01},
               "thread": {"minimum": 0.0, "maximum": 0.1}},
    "sew_trimming": {"stiffness": {"minimum": 1e-3, "maximum": 1e4}, "gap": {"minimum": 0.001, "maximum": 0.01},
                     "thread": {"minimum": 0.0, "maximum": 0.1}, "grams": {"minimum": 1e-3, "maximum": 1e4}},
    "topstitch": {"offset": {"minimum": -1.0, "maximum": 1.0}, "length": {"minimum": 0.0005, "maximum": 1.0},
                  "gap": {"minimum": 0.0, "maximum": 1.0}, "thread": {"minimum": 0.00005, "maximum": 0.1},
                  "lift": {"minimum": -1000.0, "maximum": 1000.0}},
    "bar_tack": {"width": {"minimum": 0.0001, "maximum": 1.0}, "thread": {"minimum": 0.00005, "maximum": 0.1},
                  "lift": {"minimum": -1000.0, "maximum": 1000.0}},
    "buttonhole": {"width": {"minimum": 0.0001, "maximum": 1.0}, "thread": {"minimum": 0.00005, "maximum": 0.1},
                   "lift": {"minimum": -1000.0, "maximum": 1000.0}},
    "turn_edge": {"width": {"minimum": 0.0, "maximum": 1.0}, "layers": {"minimum": 1.0, "maximum": 10.0}},
    "tack": {"radius": {"minimum": 0.0005, "maximum": 1.0}, "distance": {"minimum": 0.0001, "maximum": 1.0},
             "strength": {"minimum": 0.0, "maximum": 1.0e6}},
    "suggest_seams": {"min_score": {"minimum": 0.0, "maximum": 1.0},
                      "max_ease_percent": {"minimum": 0.0, "maximum": 1000.0}},
    "set_pdrd_hinge": {"pca_axis": {"minimum": 0, "maximum": 2}},
    "set_scene_parameters": {"schwarz_levels": {"minimum": 1, "maximum": 2}},
    "set_solver_gpu": {
        "index": {"minimum": -1, "maximum": MAX_DEVICE_INDEX}},
    "set_save_checkpoint_frames": {
        "frames": {"items": {"maximum": MAX_TIMELINE_FRAME}},
    },
    "set_group_overlay_color": {
        channel: {"minimum": 0.0, "maximum": 1.0} for channel in "rgba"
    },
}


def _map_parameters_offered() -> list:
    """The material-map parameters a map may take: the enum, less 'pressure'."""
    return [key for key in _map_parameters_known() if key != "pressure"]


def _map_parameters_known() -> list:
    from ..models.material_maps import enum_items

    return [key for key, _label, _desc, _num in enum_items()]


def _statistics_channels() -> list:
    """Every channel id get_object_statistics_series reads."""
    from ..core.statistics_cache import CHANNELS

    return [identifier for identifier, *_rest in CHANNELS]


def _statistics_exports() -> list:
    """Every value the panel's Export CSV offers, of any object."""
    from ..ui.dynamics.statistics import _EXPORT_METRICS

    return [identifier for identifier, _label, _channels in _EXPORT_METRICS]


def _keyable_scene_settings() -> list:
    """Every scene setting set_scene_keyframe can key."""
    from ..core.encoder.scene_anim import KEYABLE_SCENE_SETTINGS

    return sorted(KEYABLE_SCENE_SETTINGS)


def _intersection_allowance_keys() -> list:
    """Every key set_intersection_allowance_objects names an allowance by."""
    from ..models.intersection_allowances import INTERSECTION_ALLOWANCES

    return [spec.key for spec in INTERSECTION_ALLOWANCES]


# The choices of arguments no property carries one for: {tool: {argument:
# (offered, spelled)}}. ``offered`` is the enum the schema states; ``spelled``
# is every identifier a call may name, which can be a longer list when the
# handler refuses one by a reason of its own (a refusal worth more than the
# enum's "must be one of").
ARGUMENT_CHOICES = {
    "add_material_map": {
        "parameter": (_map_parameters_offered, _map_parameters_known)},
    "set_material_map": {
        "parameter": (_map_parameters_offered, _map_parameters_known)},
    "set_scene_keyframe": {
        "setting": (_keyable_scene_settings, _keyable_scene_settings)},
    "remove_scene_keyframe": {
        "setting": (_keyable_scene_settings, _keyable_scene_settings)},
    "set_intersection_allowance_objects": {
        "allowance": (_intersection_allowance_keys, _intersection_allowance_keys)},
    "get_object_statistics_series": {
        "channel": (_statistics_channels, _statistics_channels)},
    "export_statistics_csv": {
        "value": (_statistics_exports, _statistics_exports)},
}


def enrich_tool_schema(schema: dict, func) -> dict:
    """*schema* with the limits of every bound argument's property stated."""
    bound = tool_bindings(schema["name"], func)
    stated = ARGUMENT_BOUNDS.get(schema["name"], {})
    enriched = dict(schema)
    input_schema = dict(enriched["inputSchema"])
    properties = dict(input_schema.get("properties", {}))
    for name, facts in stated.items():
        if name in properties and name not in bound:
            merged = {**properties[name], **facts}
            # A bound on the elements of a list keeps what the list's own
            # schema says of them (their type).
            if isinstance(facts.get("items"), dict) and isinstance(
                    properties[name].get("items"), dict):
                merged["items"] = {**properties[name]["items"], **facts["items"]}
            properties[name] = merged
    for name, (offered, _spelled) in ARGUMENT_CHOICES.get(schema["name"], {}).items():
        if name in properties:
            properties[name] = {**properties[name], "enum": offered()}
    for name, prop in bound.items():
        if name not in properties:
            continue
        argument = dict(properties[name])
        facts = schema_facts(prop)
        if "items" in facts and isinstance(argument.get("items"), dict):
            facts["items"] = {**argument["items"], **facts["items"]}
        argument.update(facts)
        properties[name] = argument
    # Every enum is read by the one rule of ``canonical_choice``, which the
    # description of each says.
    from .decorators import ENUM_SPELLING_NOTE

    for name, argument in properties.items():
        offers_text = argument.get("enum") or any(
            member.get("enum") for member in argument.get("anyOf", ()))
        if offers_text and ENUM_SPELLING_NOTE not in argument.get("description", ""):
            said = argument.get("description", "").rstrip()
            if said and said[-1] not in ".!?":
                said += "."
            properties[name] = {
                **argument,
                "description": (said + " " + ENUM_SPELLING_NOTE).strip(),
            }
    # Every number a call carries is read as a whole 32-bit number or a
    # single-precision one (decorators.integer_argument and _check_storable
    # refuse the rest by name), so the schema says so wherever a property or a
    # stated bound has not already narrowed it.
    for name, argument in properties.items():
        properties[name] = _with_storable_limits(argument)
    input_schema["properties"] = properties
    enriched["inputSchema"] = input_schema
    return enriched


def _with_storable_limits(argument: dict) -> dict:
    """*argument* with the storable range of its numbers (and of the numbers
    its list holds) stated where it states none."""
    from .decorators import _FLOAT_LIMIT, _INT_MAX, _INT_MIN

    kind = argument.get("type")
    if kind == "integer":
        return {"minimum": _INT_MIN, "maximum": _INT_MAX, **argument}
    if kind == "number":
        return {"minimum": -_FLOAT_LIMIT, "maximum": _FLOAT_LIMIT, **argument}
    items = argument.get("items")
    if kind == "array" and isinstance(items, dict):
        return {**argument, "items": _with_storable_limits(items)}
    return argument


def _float32_image(value: float) -> float:
    try:
        return struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:
        return float(value)


def stored_equal(owner, name: str, value) -> bool:
    """Whether *owner* already holds *value* in its property *name*.

    Compared in the property's own number type: a float property is a C
    float, so the 0.3 a client writes is the value it stores as
    0.30000001192092896, and the two are the same value, not a change.
    """
    held = getattr(owner, name)
    prop = owner.bl_rna.properties.get(name)
    is_float = prop is not None and prop.type == "FLOAT"

    def same(a, b):
        if is_float and isinstance(b, int | float) and not isinstance(b, bool):
            return a == _float32_image(float(b))
        return a == b

    if isinstance(value, list | tuple):
        return (isinstance(held, list | tuple) or hasattr(held, "__len__")) \
            and len(held) == len(value) \
            and all(same(a, b) for a, b in zip(held, value))
    return same(held, value)


def assignment_refusal(prop, label: str, value) -> str | None:
    """Why assigning *value* to the property would raise, or None.

    What Blender refuses at the assignment: a value of another type (a string
    for a number, a float for an integer, anything but True/False or 0/1 for
    a switch), a vector of another length, and an enum identifier the
    property does not have. Asked of a whole file's values before the first
    is written, so a value an older add-on wrote no longer stops a load
    halfway with the values before it already applied. An enum whose items
    are computed when asked (an empty ``enum_items`` here) is left to the
    assignment.
    """
    kind = prop.type
    length = getattr(prop, "array_length", 0)
    if kind in ("FLOAT", "INT", "BOOLEAN") and length:
        if not isinstance(value, (list, tuple)) or len(value) != length:
            return f"{label} must be a list of {length} numbers, got {value!r}"
        items = list(value)
    else:
        items = [value]
    for item in items:
        if kind == "BOOLEAN":
            if not (isinstance(item, bool) or (type(item) is int and item in (0, 1))):
                return f"{label} must be true or false, got {value!r}"
        elif kind == "INT":
            if not isinstance(item, int):
                return f"{label} must be an integer, got {value!r}"
        elif kind == "FLOAT":
            if not isinstance(item, (int, float)):
                return f"{label} must be a number, got {value!r}"
        elif kind == "STRING":
            if not isinstance(item, str):
                return f"{label} must be a string, got {value!r}"
        elif kind == "ENUM":
            known = [entry.identifier for entry in prop.enum_items]
            if prop.is_enum_flag:
                if not isinstance(item, (list, tuple, set)) or not all(
                    isinstance(part, str) for part in item
                ):
                    return f"{label} must be a list of names, got {value!r}"
                wanted = list(item)
            else:
                if not isinstance(item, str):
                    return f"{label} must be a name, got {value!r}"
                wanted = [item]
            unknown = [part for part in wanted if known and part not in known]
            if unknown:
                return (
                    f"{label} must be one of {', '.join(known)}, got "
                    f"{', '.join(unknown)}"
                )
    return None


def value_refusal(prop, label: str, value) -> str | None:
    """Why *value* is one the property would not store as written, or None.

    Only a number past the property's own minimum or maximum is judged here,
    which is the write Blender silently turns into its nearest limit. A value
    of the wrong type is left to the handler and to the assignment, which
    name the type they take, and an enum identifier to the handler, which
    accepts the spellings its description gives.
    """
    if prop.type not in ("FLOAT", "INT"):
        return None
    if prop.array_length:
        if not isinstance(value, (list, tuple)):
            return None
        components = list(value)
    else:
        components = [value]
    low, high = prop.hard_min, prop.hard_max
    for component in components:
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            continue
        if isinstance(component, float) and not math.isfinite(component):
            continue
        image = (
            float(component) if prop.type == "INT"
            else _float32_image(float(component))
        )
        if not low <= image <= high:
            shown_low, shown_high = _bounds(prop)
            # A side the property registers without a bound of its own is
            # not shown (a schema stating it would read as a limit), but a
            # value past it is still refused, and the text must name the
            # side that was crossed: "at least 0" for 2147483648 is false.
            if image > high and shown_high is None:
                shown_high = int(high) if prop.type == "INT" else float32_decimal(high)
            elif image < low and shown_low is None:
                shown_low = int(low) if prop.type == "INT" else float32_decimal(low)
            span = (
                f"at least {shown_low}" if shown_high is None
                else f"at most {shown_high}" if shown_low is None
                else f"within [{shown_low}, {shown_high}]"
            )
            return (
                f"{label} must be {span}, got {value!r}. The property stores "
                "the nearest limit for a value past one, so the setting would "
                "not be the value asked for."
            )
    return None


def canonical_arguments(tool_name: str, func, passed: dict) -> dict:
    """*passed* with every bound enum argument spelled as its property offers it.

    The same rule as a ``Literal`` argument (``decorators.canonical_choice``):
    the offered identifier, or its letters in another case or with spaces
    around them. Text that names none is left as it is, for the handler to
    refuse by name.
    """
    from .decorators import canonical_choice

    if (tool_name not in TOOL_PROPERTY_BINDINGS
            and tool_name not in TOOL_NATIVE_BINDINGS
            and tool_name not in ARGUMENT_CHOICES):
        return passed

    spelled = dict(passed)
    for name, (_offered, known) in ARGUMENT_CHOICES.get(tool_name, {}).items():
        member = canonical_choice(spelled.get(name), known())
        if member is not None:
            spelled[name] = member
    for name, prop in tool_bindings(tool_name, func).items():
        value = spelled.get(name)
        if prop.type != "ENUM" or prop.is_enum_flag or not isinstance(value, str):
            continue
        member = canonical_choice(value, offered_enum_identifiers(prop))
        if member is not None:
            spelled[name] = member
    return spelled


def canonical_property_value(prop, value):
    """*value* spelled as the enum property *prop* names it, else as it came.

    The one rule of ``canonical_choice`` for a value that travels inside a
    dict argument (a material parameter, a connection setting): the
    identifier, or its letters in another case or with spaces around them.
    Every identifier the property carries counts, a withdrawn one included,
    so the refusal of that one is still its own. Anything else is left for
    the caller's refusal to name.
    """
    from .decorators import canonical_choice

    if prop.type != "ENUM" or prop.is_enum_flag or not isinstance(value, str):
        return value
    member = canonical_choice(value, [item.identifier for item in prop.enum_items])
    return value if member is None else member


def check_arguments(tool_name: str, func, passed: dict) -> None:
    """Refuse a call whose bound argument lies outside its property's limits.

    *passed* holds the arguments the caller gave; an argument left out takes
    the handler's own default and is not judged. Raises the handler
    ValidationError naming the argument and the limits.
    """
    if (tool_name not in TOOL_PROPERTY_BINDINGS
            and tool_name not in TOOL_NATIVE_BINDINGS):
        return
    from .decorators import ValidationError

    for name, prop in tool_bindings(tool_name, func).items():
        value = passed.get(name)
        if value is None:
            continue
        # A vector of another length or a choice the property does not have
        # raises at the assignment, after the settings before it were
        # written, so both are refused here.
        refusal = None
        if getattr(prop, "array_length", 0) or prop.type == "ENUM":
            refusal = assignment_refusal(prop, name, value)
        refusal = refusal or value_refusal(prop, name, value)
        if refusal is not None:
            raise ValidationError(refusal)
