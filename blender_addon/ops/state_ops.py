# License: GPL-3.0-or-later
"""State manipulation operators for bpy.ops.zozo_contact_solver.set().

Provides a unified `set` operator that writes to scene.state, scene.ssh_state,
or ObjectGroup properties based on the key (and optional group_uuid).
"""

import bpy  # pyright: ignore
from bpy.props import StringProperty  # pyright: ignore
from ..i18n.text import iface_, tip_

from ..mcp.decorators import (
    integer_argument,
    number_argument,
    parse_bool_text,
    whole_number_text,
)
from ..models.defaults import SCENE_PARAM_ALIASES
from ..models.groups import get_addon_data


def _coerce_value(prop_group, key, value_str):
    """Convert a string value to the property's actual type using bl_rna introspection."""
    bl_props = prop_group.bl_rna.properties
    if key not in bl_props:
        raise KeyError(f"Property '{key}' not found")

    prop_info = bl_props[key]
    prop_type = prop_info.type

    is_array = getattr(prop_info, "is_array", False)

    if prop_type == "FLOAT" and is_array:
        import ast
        parsed = ast.literal_eval(value_str)
        # Each element by the rule of an MCP number argument: float() takes
        # "nan" and "inf", which no setting holds.
        return tuple(number_argument(key, x) for x in parsed)
    elif prop_type == "FLOAT":
        return number_argument(key, value_str)
    elif prop_type == "INT" and is_array:
        import ast
        parsed = ast.literal_eval(value_str)
        # Each element by the rule of an MCP integer argument: int() would
        # truncate 1.5 to 1 and take True for 1.
        return tuple(integer_argument(key, x) for x in parsed)
    elif prop_type == "INT":
        # Read by the rule of an MCP integer argument (whole_number_text), so
        # the same text sets the same value through solver.param and MCP.
        number = whole_number_text(value_str)
        if number is None:
            raise ValueError(f"{value_str[:40]!r} is not a whole number")
        return number
    elif prop_type == "POINTER":
        # A datablock pointer (the force field's Collection or script Text;
        # the Object entry serves any Object pointer) is named; an empty name
        # clears it. A name that resolves to nothing is refused rather than
        # read as clearing.
        if value_str in ("", "None"):
            return None
        collections = {
            "Object": bpy.data.objects,
            "Collection": bpy.data.collections,
            "Text": bpy.data.texts,
        }
        kind = prop_info.fixed_type.identifier
        source = collections.get(kind)
        if source is None:
            raise TypeError(f"'{key}' points to a {kind}, which cannot be set by name")
        found = source.get(value_str)
        if found is None:
            raise KeyError(f"no {kind} named {value_str!r}")
        return found
    elif prop_type == "BOOLEAN":
        parsed = parse_bool_text(value_str)
        if parsed is None:
            raise ValueError(f"{value_str!r} is not a boolean")
        return parsed
    elif prop_type == "ENUM":
        # The one rule of every enum argument: the identifier, or its letters
        # in another case or with spaces around them (an MCP tool reads it so).
        from ..mcp.rna_bindings import canonical_property_value

        return canonical_property_value(prop_info, value_str)
    elif prop_type == "STRING":
        if key == "project_name":
            # A line break, which the panel's one-line field cannot hold, or a
            # bidirectional control, which redraws the name as another:
            # set_scene_parameters refuses both, and so does a script.
            from ..core.display_names import unshowable_character_refusal

            unshowable = unshowable_character_refusal(key, value_str)
            if unshowable:
                raise ValueError(unshowable)
        return value_str
    else:
        return value_str


def _set_refused(owner, key: str, converted) -> str | None:
    """Assign *converted* to *owner*.*key*, and answer why a profile dropdown
    refused it (ui/profile_selection.py), else None. A refused profile entry
    writes nothing, as in the panel and over MCP."""
    from ..ui.profile_selection import SELECTIONS, reported_by_caller, row_refusal

    if key not in SELECTIONS:
        setattr(owner, key, converted)
        return None
    with reported_by_caller():
        setattr(owner, key, converted)
    if getattr(owner, key) == converted:
        return None
    return row_refusal(owner, key)


# [node] none: the Python API's property setter, with no button
# [feature] op:zozo_contact_solver.set
class ZOZO_CTS_OT_Set(bpy.types.Operator):
    """Set a scene/SSH/group property by key name with auto type conversion."""

    bl_idname = "zozo_contact_solver.set"
    bl_label = "Set Property"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:ZOZO_CTS_OT_Set.key
    key: StringProperty(name="Key", description="Property name to set")  # pyright: ignore
    # [feature] prop:ZOZO_CTS_OT_Set.value
    value: StringProperty(name="Value", description="Value as string (auto-converted)")  # pyright: ignore
    # [feature] prop:ZOZO_CTS_OT_Set.group_uuid
    group_uuid: StringProperty(
        name="Group UUID",
        default="",
        description="UUID of the object group (optional, for group properties)",
    )  # pyright: ignore

    def _refresh_ui(self, context):
        """Tag all areas for redraw so UI reflects the change."""
        from ..core.utils import redraw_all_areas
        redraw_all_areas(context)

    def execute(self, context):
        scene = context.scene
        key = self.key
        value_str = self.value

        if not key:
            # [feature] msg:ZOZO_CTS_OT_Set.key_is_required
            self.report({"ERROR"}, iface_("key is required"))
            return {"CANCELLED"}

        # If group_uuid is provided, target ObjectGroup
        if self.group_uuid:
            from ..models.groups import get_group_by_uuid

            group = get_group_by_uuid(scene, self.group_uuid)
            if not group:
                # [feature] msg:ZOZO_CTS_OT_Set.group_with_uuid_not_found
                self.report({"ERROR"}, iface_("Group with UUID '{uuid}' not found").format(uuid=self.group_uuid))
                return {"CANCELLED"}
            try:
                converted = _coerce_value(group, key, value_str)
                refusal = _set_refused(group, key, converted)
                if refusal is not None:
                    self.report({"ERROR"}, refusal)
                    return {"CANCELLED"}
                self._refresh_ui(context)
                return {"FINISHED"}
            except KeyError:
                # [feature] msg:ZOZO_CTS_OT_Set.property_not_found_on_objectgroup
                self.report({"ERROR"}, iface_("Property '{key}' not found on ObjectGroup").format(key=key))
                return {"CANCELLED"}
            except Exception as e:
                # [feature] msg:ZOZO_CTS_OT_Set.failed_to_set_group_property
                self.report({"ERROR"}, iface_("Failed to set group property '{key}': {error}").format(key=key, error=e))
                return {"CANCELLED"}

        # Scene/SSH parameter aliases for backward compatibility. Applied only
        # on the scene path so group-targeted keys keep the caller's name in
        # any error message.
        key = SCENE_PARAM_ALIASES.get(key, key)

        # Try addon_data.state first
        addon_data = get_addon_data(scene)
        if addon_data and hasattr(addon_data, "state"):
            state = addon_data.state
            bl_props = state.bl_rna.properties
            if key in bl_props:
                try:
                    converted = _coerce_value(state, key, value_str)
                    refusal = _set_refused(state, key, converted)
                    if refusal is not None:
                        self.report({"ERROR"}, refusal)
                        return {"CANCELLED"}
                    self._refresh_ui(context)
                    return {"FINISHED"}
                except Exception as e:
                    # [feature] msg:ZOZO_CTS_OT_Set.failed_to_set_state
                    self.report({"ERROR"}, iface_("Failed to set state.{key}: {error}").format(key=key, error=e))
                    return {"CANCELLED"}

        # Try addon_data.ssh_state
        if addon_data and hasattr(addon_data, "ssh_state"):
            ssh_state = addon_data.ssh_state
            bl_props = ssh_state.bl_rna.properties
            if key in bl_props:
                # The lock the panel and set_connection_settings apply: most
                # connection settings are fixed while a connection is up.
                # The solver GPU is not, as in the panel.
                from ..mcp.handlers.connection import (
                    _CONNECTION_SETTINGS_ELSEWHERE,
                    _connection_setting_lock,
                )

                if _CONNECTION_SETTINGS_ELSEWHERE.get(key) != "set_solver_gpu":
                    reason = _connection_setting_lock(key)
                    if reason is not None:
                        # [feature] msg:ZOZO_CTS_OT_Set.failed_to_set_ssh_state
                        self.report(
                            {"ERROR"},
                            iface_("Failed to set ssh_state.{key}: {error}").format(
                                key=key, error=reason
                            ),
                        )
                        return {"CANCELLED"}
                try:
                    converted = _coerce_value(ssh_state, key, value_str)
                    refusal = _set_refused(ssh_state, key, converted)
                    if refusal is not None:
                        self.report({"ERROR"}, refusal)
                        return {"CANCELLED"}
                    self._refresh_ui(context)
                    return {"FINISHED"}
                except Exception as e:
                    self.report({"ERROR"}, iface_("Failed to set ssh_state.{key}: {error}").format(key=key, error=e))
                    return {"CANCELLED"}

        # [feature] msg:ZOZO_CTS_OT_Set.property_not_found_in_addon_state
        self.report(
            {"ERROR"},
            iface_("Property '{key}' not found in addon state or ssh_state").format(key=key),
        )
        return {"CANCELLED"}


_classes = [
    ZOZO_CTS_OT_Set,
]


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
