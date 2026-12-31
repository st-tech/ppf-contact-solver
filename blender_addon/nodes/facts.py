# File: nodes/facts.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the node catalog asks of the add-on, answered from the live tool
# schemas and property registrations, so a node offers what the tool that
# writes the same setting takes.

from __future__ import annotations

from types import SimpleNamespace

_JSON_TYPES = {"FLOAT": "number", "INT": "integer", "BOOLEAN": "boolean", "STRING": "string", "ENUM": "string"}
# What a widget shows differently from a plain number or vector.
_SHOWN_SUBTYPES = ("ANGLE", "PERCENTAGE", "COLOR", "COLOR_GAMMA")

# The material settings in the order the group panel draws them, under the
# heading Add Setting lists each by.
MATERIAL_SECTIONS = (
    ("Material", (
        "shell_model", "solid_model", "rod_model", "shell_density", "solid_density", "rod_density", "pdrd_density",
        "pdrd_restitution", "sand_grain_radius", "sand_particle_mass", "sand_friction", "shell_young_modulus",
        "solid_young_modulus", "rod_young_modulus", "young_mod_density_normalized", "shell_poisson_ratio",
        "solid_poisson_ratio", "friction", "length_factor", "shrink")),
    ("Contact", (
        "use_group_bounding_box_diagonal", "contact_gap", "contact_offset", "contact_gap_rat", "contact_offset_rat",
        "contact_gap_limit_percent")),
    ("Bend", ("bend", "bend_warp", "bend_weft", "bend_rest_angle_source")),
    ("Threads", ("warp_scale", "weft_scale", "enable_shear_ratio", "shear_ratio")),
    ("Shrink", ("shrink_x", "shrink_y")),
    ("Strain Limit", ("enable_strain_limit", "strain_limit_percent", "shear_limit_degrees", "ease_in")),
    ("Inflate", ("enable_inflate", "inflate_pressure")),
    ("Plasticity", (
        "enable_plasticity", "plasticity", "plasticity_threshold", "keep_folds", "fold_radius",
        "fold_share", "bend_friction", "bend_friction_range",
        "enable_bend_plasticity", "bend_plasticity",
        "bend_plasticity_threshold", "bend_recovery", "bend_creep_max_speed")),
    ("Skin", (
        "enable_skin", "skin_young_modulus", "skin_poisson_ratio", "enable_skin_strain_limit",
        "skin_strain_limit_percent")),
    ("Damping", ("deformation_damping", "bending_damping")),
    ("Stitch", ("stitch_weld", "stitch_stiffness")),
    ("Soft Constraint", ("enable_soft_constraint", "soft_constraint_stiffness")),
    ("Intersections", (
        "allow_self_intersection", "allow_self_intersection_all_objects", "allow_inter_object_intersection",
        "allow_inter_object_intersection_all_objects", "allow_inter_group_intersection",
        "allow_inter_group_intersection_all_objects", "allow_existing_intersection",
        "allow_existing_intersection_all_objects", "allow_rest_proximity", "rest_proximity_distance")),
    ("Force Fields", ("force_field_weight",)),
    ("Fluid Simulator", ("fluid_sim", "strand_diameter")),
)

# Property names that say too little away from the panel box they sit in.
_LABELS = {
    "plasticity": "Plasticity Theta",
    "plasticity_threshold": "Plasticity Threshold",
    "bend_plasticity": "Bend Plasticity Theta",
    "bend_plasticity_threshold": "Bend Plasticity Threshold",
    "bend_creep_max_speed": "Bend Creep Max Speed",
    "soft_constraint_stiffness": "Soft Constraint Stiffness",
}


def _schema_of(prop) -> dict:
    from ..mcp.rna_bindings import property_description, schema_facts

    schema = {"description": property_description(prop), **schema_facts(prop)}
    if getattr(prop, "array_length", 0):
        schema["type"] = "array"
        schema["items"] = {"type": _JSON_TYPES[prop.type], **schema.get("items", {})}
    else:
        schema["type"] = _JSON_TYPES[prop.type]
    return schema


# The same for tool arguments, whose property names lean on a panel heading.
_ARGUMENT_LABELS = {
    "wind_direction": "Wind Direction",
    "wind_strength": "Wind Strength (m/s)",
    "use_pin_duration": "Release",
    "pin_duration": "Release After (frames)",
    "pull_strength": "Pull Strength",
    "spin_axis": "Spin Axis",
    "scale_factor": "Scale Factor",
}


def _unshared(rows: dict) -> dict:
    """*rows* (input -> how it is shown) without the labels two of them share,
    so each of those keeps its own name."""
    used = [row["label"] for row in rows.values()]
    return {name: {k: v for k, v in row.items() if k != "label" or used.count(v) == 1} for name, row in rows.items()}


def _presentation(prop) -> dict:
    """How the add-on shows *prop*: the fields of a socket beyond its value."""
    from ..mcp.rna_bindings import unit_of

    shown = {"label": prop.name}
    if prop.type == "ENUM":
        shown["choice_names"] = tuple((e.identifier, e.name) for e in prop.enum_items if e.name)
    unit = getattr(prop, "unit", "NONE")
    # Blender packs some units into the subtype, which then reads as no item.
    subtype = "ANGLE" if unit == "ROTATION" else prop.subtype if unit == "NONE" else ""
    if subtype in _SHOWN_SUBTYPES:
        shown["subtype"] = subtype
    if prop.type == "FLOAT":
        if unit_of(prop) is not None:
            shown["unit"] = unit_of(prop)
        if prop.precision > 4:
            shown["precision"] = prop.precision
    return shown


def _default_of(prop):
    from ..core.float_text import float32_decimal

    cast = float32_decimal if prop.type == "FLOAT" else (lambda v: v)
    if getattr(prop, "array_length", 0):
        return [cast(v) for v in prop.default_array]
    return cast(prop.default)


class Facts:
    def __init__(self):
        self._tools: dict = {}
        self._material: dict = {}
        self._connection: dict = {}
        self._scene_defaults: dict = {}

    def tool_names(self) -> list:
        from ..mcp.decorators import get_handler_registry

        # A graph's own tools are left out: an action that edits or runs the
        # graph it is a step of would change it under the run.
        own = _own_tools()
        return sorted(n for n in get_handler_registry() if n not in own)

    def tool(self, name: str) -> dict:
        if name not in self._tools:
            from ..mcp.decorators import get_handler_registry
            from ..mcp.rna_bindings import enrich_tool_schema, tool_bindings

            if name not in self.tool_names():
                from .graph import near

                raise KeyError(f"the add-on has no tool '{name}' an action can run{near(name, self.tool_names())}")
            info = get_handler_registry()[name]
            func = getattr(info["func"], "_original_func", info["func"])
            schema = enrich_tool_schema(dict(info["schema"]), func)
            shown = _unshared({
                arg: {**_presentation(prop), **({"label": _ARGUMENT_LABELS[arg]} if arg in _ARGUMENT_LABELS else {})}
                for arg, prop in tool_bindings(name, func).items()})
            defaults = info["schema"]["inputSchema"]["properties"]
            for arg, prop in tool_bindings(name, func).items():
                # Where the tool says no default, the panel's property does.
                if prop.type in ("FLOAT", "INT", "BOOLEAN") and defaults.get(arg, {}).get("default") is None:
                    shown[arg] = {**shown[arg], "start": _default_of(prop)}
            for arg, row in shown.items():
                properties = schema["inputSchema"]["properties"]
                if arg in properties:
                    properties[arg] = {**properties[arg], "ui": row}
            self._tools[name] = schema
        return self._tools[name]

    def argument_error(self, tool: str, name: str, value) -> str:
        """Why *tool* would refuse *value* as its argument *name*, or "". The
        reading the MCP server does of a call's arguments."""
        from typing import get_type_hints

        from ..mcp.decorators import ValidationError, _check_storable, checked_argument, get_handler_registry

        info = get_handler_registry()[tool]
        hint = get_type_hints(getattr(info["func"], "_original_func", info["func"])).get(name)
        try:
            if hint is not None:
                value = checked_argument(name, value, hint)
            _check_storable(name, value)
        except ValidationError as exc:
            return str(exc)
        return ""

    def material(self, object_type: str) -> dict:
        if object_type not in self._material:
            from ..core.encoder.param_anim import keyable_material_props
            from ..mcp.handlers.group import _MATERIAL_PROPERTIES_BY_TYPE
            from ..models.intersection_allowances import INTERSECTION_ALLOWANCES
            from ..models.material_maps import MATERIAL_MAP_BASE_PROP
            from ..ui.object_group import _ROD_SWITCH_VALUES, ObjectGroup

            rna = ObjectGroup.bl_rna.properties
            keyable: set = set()
            for relative in (True, False):
                keyable |= set(keyable_material_props(SimpleNamespace(
                    object_type=object_type, use_group_bounding_box_diagonal=relative)))
            mapped = {bases[object_type]: key for key, bases in MATERIAL_MAP_BASE_PROP.items()
                      if object_type in bases}
            fixed = {"SAND": {"sand_grain_radius"}, "STATIC": {"allow_self_intersection"}}.get(object_type, set())
            labels = dict(_LABELS)
            for spec in INTERSECTION_ALLOWANCES:
                labels[spec.all_objects_prop] = f"{rna[spec.enable_prop].name}: All Objects"
            offered = _MATERIAL_PROPERTIES_BY_TYPE[object_type] - fixed
            ordered = [(section, n) for section, names in MATERIAL_SECTIONS for n in names if n in offered]
            listed = {n for _, n in ordered}
            ordered += [("Other", n) for n in sorted(offered - listed)]
            # What a new group of this type holds, where that is not the
            # property's own default.
            retyped = _ROD_SWITCH_VALUES if object_type == "ROD" else {}
            self._material[object_type] = {
                name: {"schema": {**_schema_of(rna[name]), "ui": {
                           **_presentation(rna[name]), **({"label": labels[name]} if name in labels else {})}},
                       "default": retyped.get(name, _default_of(rna[name])), "section": section,
                       "animatable": name in keyable, "map": mapped.get(name, "")}
                for section, name in ordered
            }
        return self._material[object_type]

    def lockable(self) -> tuple:
        from ..models.material_locks import LOCKABLE_MATERIAL_PROPS

        return LOCKABLE_MATERIAL_PROPS

    def switches(self) -> dict:
        from ..mcp.handlers.group import _FIELDS_BEHIND_SWITCH

        return _FIELDS_BEHIND_SWITCH

    def scene_animatable(self) -> frozenset:
        from ..core.encoder.scene_anim import KEYABLE_SCENE_SETTINGS

        return frozenset(KEYABLE_SCENE_SETTINGS)

    def scene_defaults(self) -> dict:
        if not self._scene_defaults:
            from ..ui.state import State

            for name, arg in self.tool("set_scene_parameters")["inputSchema"]["properties"].items():
                prop = State.bl_rna.properties.get("gravity_3d" if name == "gravity" else name)
                if prop is None:
                    continue
                value = _default_of(prop)
                if arg.get("type") == "integer" and isinstance(value, str):
                    value = int(value.rpartition("_")[2])  # LEVEL_2
                self._scene_defaults[name] = value
        return self._scene_defaults

    def connection(self) -> dict:
        if not self._connection:
            from ..mcp.handlers.connection import _connection_settings
            from ..ui.state import SSHState

            settings = sorted(_connection_settings(SSHState).items())
            shown = _unshared({name: _presentation(prop) for name, prop in settings})
            self._connection = {
                name: {"schema": {**_schema_of(prop), "ui": shown[name]}, "default": _default_of(prop)}
                for name, prop in settings
            }
        return self._connection

    def subgraph(self, name: str) -> dict:
        from .catalog import Socket
        from .graph import interface
        from .tree import find_tree, interface_rows

        tree = find_tree(name)
        if tree is None:
            return {"inputs": [], "outputs": []}
        sides = interface({"nodes": interface_rows(tree)})
        return {side: [Socket(n, kind, default) for n, kind, default in rows] for side, rows in sides.items()}


def _own_tools() -> frozenset:
    from ..mcp.handlers import nodes

    return nodes.GRAPH_TOOLS


_catalog = None


def catalog():
    """The node catalog of the running add-on."""
    global _catalog
    if _catalog is None:
        from .catalog import build

        _catalog = build(Facts())
    return _catalog


def forget_catalog() -> None:
    global _catalog
    _catalog = None
