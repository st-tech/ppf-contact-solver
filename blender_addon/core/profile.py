# File: profile.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Connection profile loading from TOML files.

import io
import os
import sys
import tomllib

from .float_text import decimal_floats
from .replace_file import replacing
from ..i18n.text import iface_

# TOML "type" string → SSHState.server_type enum value
PROFILE_TYPE_MAP = {
    "SSH": "CUSTOM",
    "SSH Command": "COMMAND",
    "Docker": "DOCKER",
    "Docker over SSH": "DOCKER_SSH",
    "Docker over SSH Command": "DOCKER_SSH_COMMAND",
    "Windows Native": "WIN_NATIVE",
    "macOS Native": "MAC_NATIVE",
    "Linux Native": "LINUX_NATIVE",
}

# Types a profile file may still name that the add-on no longer offers, mapped
# to what they became. A profile is a file the USER wrote and keeps, so a name
# that was documented has to keep working: `apply_profile` answers False for an
# unknown type and the caller reports the profile as invalid, which for a
# retired name would tell the artist their own file is wrong rather than that
# the type moved. "Local" became the platform's native connection, the same
# place `core.migrate_renames.migrate_retired_connection` sends a saved .blend.
_RETIRED_PROFILE_TYPES = {
    "Local": {
        "win32": "WIN_NATIVE",
        "darwin": "MAC_NATIVE",
    },
}
_RETIRED_PROFILE_DEFAULT = {"Local": "LINUX_NATIVE"}

# TOML keys a profile file may still carry for a field that no longer exists,
# mapped to the field that replaced it, per platform.
_RETIRED_PROFILE_KEYS = {
    "local_path": {
        "win32": "win_native_path",
        "darwin": "mac_native_path",
    },
}
_RETIRED_PROFILE_KEY_DEFAULT = {"local_path": "linux_native_path"}

# TOML key → SSHState property name (keys not listed here are ignored)
_SSH_STATE_FIELDS = {
    "host": "host",
    "port": "port",
    "username": "username",
    "key_path": "key_path",
    "proxy_jump": "proxy_jump",
    "command": "command",
    "container": "container",
    "remote_path": "ssh_remote_path",
    "docker_path": "docker_path",
    "win_native_path": "win_native_path",
    "mac_native_path": "mac_native_path",
    "linux_native_path": "linux_native_path",
    "solver_gpu": "solver_gpu_index",
    "solver_gpu_uuid": "solver_gpu_uuid",
    "docker_port": "docker_port",
}


class ProfileFileError(RuntimeError):
    """A profile file that exists but cannot be read or parsed."""


def load_profiles(path: str) -> dict[str, dict]:
    """Parse a TOML profile file and return all profiles.

    Args:
        path: Absolute path to the .toml file.

    Returns:
        dict mapping profile name → profile data dict. A file that does
        not exist holds no profiles ({}); a file that exists and cannot be
        read or parsed raises ProfileFileError naming the file and cause.
    """
    path = os.path.expanduser(path)
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise ProfileFileError(
            f"cannot read the profile file {path}: {e}"
        ) from e


def get_profile_names(path: str) -> list[str]:
    """Return sorted list of profile names from a TOML file."""
    profiles = load_profiles(path)
    return sorted(profiles.keys())


def apply_profile(profile: dict, ssh_state) -> bool:
    """Apply a profile dict to SSHState properties.

    Args:
        profile: Single profile dict from the TOML file.
        ssh_state: The SSHState PropertyGroup instance.

    Returns:
        True if the profile type was valid, False otherwise.
    """
    # Set server_type from "type" key
    type_str = profile.get("type", "")
    server_type = PROFILE_TYPE_MAP.get(type_str) or _retired_type(type_str)
    if server_type is None:
        return False
    ssh_state.server_type = server_type

    if "solver_gpu" in profile and "solver_gpu_uuid" not in profile:
        ssh_state.solver_gpu_uuid = ""

    # Set SSHState fields
    for toml_key, prop_name in _SSH_STATE_FIELDS.items():
        if toml_key in profile:
            setattr(ssh_state, prop_name, profile[toml_key])

    # A key for a field that no longer exists, landed on the field that
    # replaced it.
    #
    # APPLIED WHENEVER THE PROFILE CARRIES IT, and skipped only when the same
    # profile also carries the CURRENT key, which the loop above has already
    # applied. Gating it on the field being empty instead would make applying
    # one profile after another keep the first one's directory: a profile is an
    # explicit choice the artist just made, so every key in it is authoritative
    # over whatever the panel held a moment ago.
    for toml_key, platforms in _RETIRED_PROFILE_KEYS.items():
        if toml_key not in profile:
            continue
        prop_name = platforms.get(sys.platform, _RETIRED_PROFILE_KEY_DEFAULT[toml_key])
        if prop_name in profile:
            continue
        setattr(ssh_state, prop_name, profile[toml_key])

    return True


def _retired_type(type_str: str):
    """The current type a retired profile type became, or ``None``."""
    platforms = _RETIRED_PROFILE_TYPES.get(type_str)
    if platforms is None:
        return None
    return platforms.get(sys.platform, _RETIRED_PROFILE_DEFAULT[type_str])


# Reverse map: server_type enum → TOML type string
_REVERSE_TYPE_MAP = {v: k for k, v in PROFILE_TYPE_MAP.items()}


def read_connection_profile(ssh_state) -> dict:
    """Read current SSHState properties into a profile dict."""
    result = {}
    type_str = _REVERSE_TYPE_MAP.get(ssh_state.server_type)
    if type_str:
        result["type"] = type_str
    for toml_key, prop_name in _SSH_STATE_FIELDS.items():
        val = getattr(ssh_state, prop_name)
        if val is not None:
            result[toml_key] = val
    return result


# TOML key → State property name for scene params
_SCENE_PARAM_FIELDS = {
    "step_size": "step_size",
    "min_newton_steps": "min_newton_steps",
    "air_density": "air_density",
    "real_air": "real_air",
    "real_air_density": "real_air_density",
    "real_air_drag": "real_air_drag",
    "real_air_low_speed": "real_air_low_speed",
    "real_air_friction": "real_air_friction",
    "air_friction": "air_friction",
    "gravity": "gravity_3d",
    "use_scene_gravity": "use_scene_gravity",
    "frame_count": "frame_count",
    "frame_start": "frame_start",
    "use_scene_frame_start": "use_scene_frame_start",
    "frame_rate": "frame_rate",
    "use_scene_fps": "use_scene_fps",
    "time_scale": "time_scale",
    "inactive_momentum_frames": "inactive_momentum_frames",
    "sew_first_frames": "sew_first_frames",
    "wind_direction": "wind_direction",
    "wind_strength": "wind_strength",
    "vertex_air_damp": "vertex_air_damp",
    "auto_save": "auto_save",
    "auto_save_interval": "auto_save_interval",
    "line_search_max_t": "line_search_max_t",
    "constraint_ghat": "constraint_ghat",
    "cg_max_iter": "cg_max_iter",
    "cg_tol": "cg_tol",
    "precond": "precond",
    "schwarz_levels": "schwarz_levels",
    "include_face_mass": "include_face_mass",
    "repeatable": "repeatable",
    "disable_contact": "disable_contact",
    # The other solver settings the Advanced Parameters and the Save and
    # Checkpoints boxes draw, which get_scene_parameters reports: a profile
    # that left one out loaded with the scene's own value, so a saved entry
    # solved differently from one scene to the next. World Scaling, Take Unit
    # Scale from Scene and Fix XZ Above Height are left out on purpose: each
    # is a size or a height in the scene's own units, and a profile does not
    # resize the scene it is loaded into.
    "friction_mode": "friction_mode",
    "keep_states": "keep_states",
    "save_state_on_finish": "save_state_on_finish",
    "post_snap_exactly": "post_snap_exactly",
}

# TOML key → ObjectGroup property name for material params.
# Everything here is group-level. Per-assigned-object state (velocity
# overrides, collision windows, pins) lives on `AssignedObject` and is
# therefore already outside this set — do NOT mirror those into the
# profile: they are tied to a specific assigned object's identity and
# don't make sense to copy across groups.
_MATERIAL_PARAM_FIELDS = {
    "object_type": "object_type",
    "color": "color",
    "solid_model": "solid_model",
    "shell_model": "shell_model",
    "rod_model": "rod_model",
    "solid_density": "solid_density",
    "shell_density": "shell_density",
    "rod_density": "rod_density",
    "solid_young_modulus": "solid_young_modulus",
    "shell_young_modulus": "shell_young_modulus",
    "rod_young_modulus": "rod_young_modulus",
    "young_mod_density_normalized": "young_mod_density_normalized",
    "solid_poisson_ratio": "solid_poisson_ratio",
    "shell_poisson_ratio": "shell_poisson_ratio",
    "friction": "friction",
    "contact_gap": "contact_gap",
    "contact_offset": "contact_offset",
    "use_group_bounding_box_diagonal": "use_group_bounding_box_diagonal",
    "contact_gap_rat": "contact_gap_rat",
    "contact_offset_rat": "contact_offset_rat",
    "contact_gap_limit_percent": "contact_gap_limit_percent",
    "allow_rest_proximity": "allow_rest_proximity",
    "rest_proximity_distance": "rest_proximity_distance",
    "bend": "bend",
    "shrink": "shrink",
    "shrink_x": "shrink_x",
    "shrink_y": "shrink_y",
    "enable_strain_limit": "enable_strain_limit",
    "strain_limit_percent": "strain_limit_percent",
    "shear_limit_degrees": "shear_limit_degrees",
    "ease_in": "ease_in",
    "enable_inflate": "enable_inflate",
    "inflate_pressure": "inflate_pressure",
    "enable_skin": "enable_skin",
    "skin_young_modulus": "skin_young_modulus",
    "skin_poisson_ratio": "skin_poisson_ratio",
    "enable_skin_strain_limit": "enable_skin_strain_limit",
    "skin_strain_limit_percent": "skin_strain_limit_percent",
    "enable_soft_constraint": "enable_soft_constraint",
    "soft_constraint_stiffness": "soft_constraint_stiffness",
    "stitch_stiffness": "stitch_stiffness",
    "stitch_weld": "stitch_weld",
    "enable_plasticity": "enable_plasticity",
    "plasticity": "plasticity",
    "plasticity_threshold": "plasticity_threshold",
    "enable_bend_plasticity": "enable_bend_plasticity",
    "bend_plasticity": "bend_plasticity",
    "bend_plasticity_threshold": "bend_plasticity_threshold",
    "bend_recovery": "bend_recovery",
    "bend_creep_max_speed": "bend_creep_max_speed",
    "bend_rest_angle_source": "bend_rest_angle_source",
    "use_collision_windows": "use_collision_windows",
    # Every other material parameter a group holds, which the clipboard and
    # the Duplicate button copy with it. A parameter left out here kept the
    # new group's default on Duplicate and on every load, whatever the saved
    # entry was made from. The grain radius of a SAND group is not here: it
    # is the radius the group was converted at, and no write may change it.
    "allow_self_intersection": "allow_self_intersection",
    "allow_inter_object_intersection": "allow_inter_object_intersection",
    "allow_inter_group_intersection": "allow_inter_group_intersection",
    "allow_existing_intersection": "allow_existing_intersection",
    "bend_warp": "bend_warp",
    "bend_weft": "bend_weft",
    "warp_scale": "warp_scale",
    "weft_scale": "weft_scale",
    "enable_shear_ratio": "enable_shear_ratio",
    "shear_ratio": "shear_ratio",
    "keep_folds": "keep_folds",
    "fold_radius": "fold_radius",
    "fold_share": "fold_share",
    "bend_friction": "bend_friction",
    "bend_friction_range": "bend_friction_range",
    "bending_damping": "bending_damping",
    "deformation_damping": "deformation_damping",
    "force_field_weight": "force_field_weight",
    "fluid_sim": "fluid_sim",
    "strand_diameter": "strand_diameter",
    "length_factor": "length_factor",
    "pdrd_density": "pdrd_density",
    "pdrd_restitution": "pdrd_restitution",
    "sand_friction": "sand_friction",
    "sand_particle_mass": "sand_particle_mass",
}

_VECTOR_PROPERTIES = {"gravity_3d", "wind_direction", "color"}

# Retired TOML key -> its replacement. A profile written by an older build still
# carries the old key; without this the value is dropped and the profile quietly
# loads with a different simulation time base than it was saved with.
_LEGACY_SCENE_PARAM_KEYS = {
    "use_frame_rate_in_output": "use_scene_fps",
}


def _clear_scene_schedules(state) -> None:
    """Delete the keys of every setting a profile's keyframe lists schedule."""
    from .encoder.scene_anim import keyed_scene_settings
    from .scene_schedule import PARAM_FIELDS, param_props

    keyed = keyed_scene_settings(state.id_data)
    for param_type in PARAM_FIELDS:
        for prop in param_props(param_type):
            times = {p.co[0] for c in keyed.get(prop, []) for p in c.keyframe_points}
            for time_ in sorted(times):
                state.keyframe_delete(data_path=prop, frame=time_)


def apply_scene_profile(profile: dict, state) -> bool:
    """Apply a scene param profile dict to State properties."""
    profile = dict(profile)
    # The profile's keyframe lists replace the timeline schedules, whose
    # curves go first so that the profile's own values are what is written.
    if "dyn_params" in profile:
        _clear_scene_schedules(state)
    for old_key, new_key in _LEGACY_SCENE_PARAM_KEYS.items():
        if old_key in profile and new_key not in profile:
            profile[new_key] = profile.pop(old_key)
    for toml_key, prop_name in _SCENE_PARAM_FIELDS.items():
        if toml_key in profile:
            value = profile[toml_key]
            if prop_name in _VECTOR_PROPERTIES and isinstance(value, list):
                value = tuple(value)
            setattr(state, prop_name, value)
    # Restore dynamic parameters
    if "dyn_params" in profile:
        state.dyn_params.clear()
        for param_entry in profile["dyn_params"]:
            param_type = param_entry.get("param_type", "")
            keyframes = param_entry.get("keyframes", [])
            dyn_item = state.dyn_params.add()
            dyn_item.param_type = param_type
            for i, kf_entry in enumerate(keyframes):
                kf = dyn_item.keyframes.add()
                kf.frame = kf_entry.get("frame", 1)
                if i > 0:
                    kf.use_hold = kf_entry.get("use_hold", False)
                    if not kf.use_hold:
                        if param_type == "GRAVITY" and "gravity_value" in kf_entry:
                            kf.gravity_value = tuple(kf_entry["gravity_value"])
                        elif param_type == "WIND":
                            if "wind_direction_value" in kf_entry:
                                kf.wind_direction_value = tuple(kf_entry["wind_direction_value"])
                            if "wind_strength_value" in kf_entry:
                                kf.wind_strength_value = kf_entry["wind_strength_value"]
                        elif "scalar_value" in kf_entry:
                            kf.scalar_value = kf_entry["scalar_value"]
        state.dyn_params_index = 0 if len(state.dyn_params) > 0 else -1
        # Onto the sliders' curves, which the panel shows, as opening a file
        # does with a list.
        from .migrate_dyn_params import convert_legacy_dyn_params

        convert_legacy_dyn_params(state.id_data, least=1)
    # Restore invisible colliders
    if "colliders" in profile:
        apply_collider_profile(profile, state)
    if "fluid_sims" in profile:
        from ..models.fluid_sims import apply_profile_rows

        apply_profile_rows(state, profile["fluid_sims"])
    return True


def apply_material_profile(profile: dict, object_group) -> list[str]:
    """Apply a material param profile dict to ObjectGroup properties.

    A parameter the group has padlocked keeps its value, as it does against a
    preset and a paste. Every load of a material profile comes through here:
    the panel's dropdown and Reload button, and MCP load_profile.

    Returns the embedded pins left alone (apply_pin_profiles).
    """
    from ..models.intersection_allowances import unoffered_switch_refuses_value
    from ..models.material_locks import locked_props

    locked = locked_props(object_group)
    for toml_key, prop_name in _MATERIAL_PARAM_FIELDS.items():
        if toml_key in profile and prop_name not in locked:
            value = profile[toml_key]
            # The Type is written before the switches (dict order), so this
            # reads the Type the entry leaves the group with. A switch a SAND
            # group is never offered stays as it is, as in a paste.
            if unoffered_switch_refuses_value(object_group, prop_name, value):
                continue
            if prop_name in _VECTOR_PROPERTIES and isinstance(value, list):
                value = tuple(value)
            setattr(object_group, prop_name, value)
    # Restore embedded pin profiles when present (UUID-keyed apply).
    if "pins" in profile:
        return apply_pin_profiles(profile, object_group)
    return []


_TOML_STRING_ESCAPES = {
    "\\": "\\\\",
    '"': '\\"',
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
}


def _toml_escape_string(s: str) -> str:
    """Escape a Python string for a basic TOML string literal.

    TOML basic strings use backslash escapes for: backslash, double-quote,
    \\b \\t \\n \\f \\r, plus \\uXXXX for other control characters. Anything
    else is emitted as-is (TOML is UTF-8, so non-ASCII text passes through).
    """
    out = []
    for ch in s:
        esc = _TOML_STRING_ESCAPES.get(ch)
        if esc is not None:
            out.append(esc)
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return "".join(out)


def _toml_is_bare_key(s: str) -> bool:
    """TOML bare keys: [A-Za-z0-9_-]+, ASCII only."""
    if not s:
        return False
    return all((c.isascii() and c.isalnum()) or c in "_-" for c in s)


def _toml_key(s: str) -> str:
    """Format a TOML key: bare if simple, quoted otherwise."""
    if _toml_is_bare_key(s):
        return s
    return f'"{_toml_escape_string(s)}"'


def _toml_value(val) -> str:
    """Format a Python value as a TOML value string."""
    if val is None:
        # TOML has no null; emit an empty string so loader round-trips produce
        # an empty value the caller's coerce step can handle, instead of the
        # bare literal "None" which would make the whole file unparsable.
        return '""'
    if isinstance(val, bool):
        return "true" if val else "false"
    elif isinstance(val, (list, tuple)):
        items = ", ".join(_toml_value(x) for x in val)
        return f"[{items}]"
    elif isinstance(val, dict):
        # A table another entry of the file holds, such as embedded pins,
        # kept as an inline table.
        items = ", ".join(
            f"{_toml_key(k)} = {_toml_value(v)}" for k, v in val.items()
        )
        return f"{{{items}}}"
    elif isinstance(val, float):
        # The decimal a float property was written with, not the double its
        # C float widens to (0.002, not 0.0020000000949949026).
        return str(decimal_floats(val))
    elif isinstance(val, int):
        return str(val)
    elif isinstance(val, str):
        return f'"{_toml_escape_string(val)}"'
    return str(val)


def read_scene_profile(state) -> dict:
    """Read current State properties into a profile dict."""
    result = {}
    for toml_key, prop_name in _SCENE_PARAM_FIELDS.items():
        val = getattr(state, prop_name)
        if prop_name in _VECTOR_PROPERTIES:
            val = list(val)
        result[toml_key] = val
    # Dynamic parameters: grouped by param_type with nested keyframes. A
    # keyed setting's value is the one at the starting frame, followed by its
    # curve; an unconverted list from an older file is written as it is.
    from .encoder import resolve_start_frame
    from .scene_schedule import (
        PARAM_FIELDS, key_frames, param_props, profile_entry, value_at)

    scene = state.id_data
    start = resolve_start_frame(state)
    toml_keys = {prop: key for key, prop in _SCENE_PARAM_FIELDS.items()}
    dyn_entries = []
    keyed_types = set()
    for param_type in PARAM_FIELDS:
        if not key_frames(scene, param_type):
            continue
        keyed_types.add(param_type)
        for prop in param_props(param_type):
            result[toml_keys[prop]] = value_at(scene, state, prop, start)
        dyn_entries.append(profile_entry(scene, state, param_type, start))
    for dyn_item in state.dyn_params:
        if dyn_item.param_type in keyed_types:
            continue
        param_entry = {"param_type": dyn_item.param_type, "keyframes": []}
        for i, kf in enumerate(dyn_item.keyframes):
            kf_entry = {"frame": kf.frame}
            if i > 0:
                kf_entry["use_hold"] = kf.use_hold
                if not kf.use_hold:
                    if dyn_item.param_type == "GRAVITY":
                        kf_entry["gravity_value"] = list(kf.gravity_value)
                    elif dyn_item.param_type == "WIND":
                        kf_entry["wind_direction_value"] = list(kf.wind_direction_value)
                        kf_entry["wind_strength_value"] = kf.wind_strength_value
                    else:
                        kf_entry["scalar_value"] = kf.scalar_value
            param_entry["keyframes"].append(kf_entry)
        dyn_entries.append(param_entry)
    if dyn_entries:
        result["dyn_params"] = dyn_entries
    # Invisible colliders
    collider_data = read_collider_profile(state)
    if "colliders" in collider_data:
        result["colliders"] = collider_data["colliders"]
    if len(state.fluid_sims):
        from ..models.fluid_sims import read_profile_rows

        result["fluid_sims"] = read_profile_rows(state)
    return result


def read_material_profile(object_group, include_pins=False) -> dict:
    """Read current ObjectGroup properties into a profile dict."""
    result = {}
    for toml_key, prop_name in _MATERIAL_PARAM_FIELDS.items():
        val = getattr(object_group, prop_name)
        if prop_name in _VECTOR_PROPERTIES:
            val = list(val)
        result[toml_key] = val
    if include_pins:
        pin_data = read_pin_profiles(object_group)
        result.update(pin_data)
    return result


_OP_FIELDS = {
    "op_type": "op_type",
    "delta": "delta",
    "spin_axis": "spin_axis",
    "spin_angular_velocity": "spin_angular_velocity",
    "spin_flip": "spin_flip",
    "spin_center": "spin_center",
    "spin_center_mode": "spin_center_mode",
    "spin_center_vertex": "spin_center_vertex",
    "spin_center_direction": "spin_center_direction",
    "scale_factor": "scale_factor",
    "scale_center": "scale_center",
    "scale_center_mode": "scale_center_mode",
    "scale_center_vertex": "scale_center_vertex",
    "scale_center_direction": "scale_center_direction",
    "torque_axis_component": "torque_axis_component",
    "torque_magnitude": "torque_magnitude",
    "torque_flip": "torque_flip",
    "frame_start": "frame_start",
    "frame_end": "frame_end",
    "transition": "transition",
}

_OP_VECTOR_FIELDS = {"delta", "spin_axis", "spin_center", "scale_center", "spin_center_direction", "scale_center_direction"}


def read_collider_profile(state) -> dict:
    """Read current invisible colliders into a profile dict."""
    colliders = []
    for item in state.invisible_colliders:
        entry = {
            "collider_type": item.collider_type,
            "name": item.name,
            "position": list(item.position),
            "contact_gap": item.contact_gap,
            "friction": item.friction,
            # Loading an entry's colliders rebuilds the list, so a setting
            # not saved here was lost on every load (back to its default).
            "thickness": item.thickness,
            "enable_active_duration": item.enable_active_duration,
            "active_duration": item.active_duration,
        }
        if item.collider_type == "WALL":
            entry["normal"] = list(item.normal)
        else:
            entry["radius"] = item.radius
            entry["hemisphere"] = item.hemisphere
            entry["invert"] = item.invert
        kf_list = []
        for i, kf in enumerate(item.keyframes):
            kf_entry = {"frame": kf.frame}
            if i > 0:
                kf_entry["use_hold"] = kf.use_hold
                if not kf.use_hold:
                    kf_entry["position"] = list(kf.position)
                    if item.collider_type == "SPHERE":
                        kf_entry["radius"] = kf.radius
            kf_list.append(kf_entry)
        entry["keyframes"] = kf_list
        colliders.append(entry)
    result = {}
    if colliders:
        result["colliders"] = colliders
    return result


def apply_collider_profile(profile: dict, state) -> bool:
    """Apply a collider profile dict to State invisible_colliders."""
    if "colliders" not in profile:
        return True
    state.invisible_colliders.clear()
    for entry in profile["colliders"]:
        item = state.invisible_colliders.add()
        item.collider_type = entry.get("collider_type", "WALL")
        item.name = entry.get("name", "")
        if "position" in entry:
            item.position = tuple(entry["position"])
        if item.collider_type == "WALL":
            if "normal" in entry:
                item.normal = tuple(entry["normal"])
        else:
            if "radius" in entry:
                item.radius = entry["radius"]
            item.hemisphere = entry.get("hemisphere", False)
            item.invert = entry.get("invert", False)
        item.contact_gap = entry.get("contact_gap", 0.001)
        item.friction = entry.get("friction", 0.0)
        # An entry an older add-on wrote has none of these, and the new
        # collider keeps its defaults, as it did then.
        for key in ("thickness", "enable_active_duration", "active_duration"):
            if key in entry:
                setattr(item, key, entry[key])
        for i, kf_entry in enumerate(entry.get("keyframes", [])):
            kf = item.keyframes.add()
            kf.frame = kf_entry.get("frame", 1)
            if i > 0:
                kf.use_hold = kf_entry.get("use_hold", False)
                if not kf.use_hold:
                    if "position" in kf_entry:
                        kf.position = tuple(kf_entry["position"])
                    if "radius" in kf_entry:
                        kf.radius = kf_entry["radius"]
    state.invisible_colliders_index = 0 if len(state.invisible_colliders) > 0 else -1
    return True


def read_pin_operations(pin_item) -> dict:
    """Read operations from a PinVertexGroupItem into a profile dict."""
    ops = []
    for op in pin_item.operations:
        op_dict = {}
        for toml_key, prop_name in _OP_FIELDS.items():
            val = getattr(op, prop_name)
            if prop_name in _OP_VECTOR_FIELDS:
                val = list(val)
            op_dict[toml_key] = val
        ops.append(op_dict)
    return {"operations": ops}


PIN_HAS_OWN_MOTION = (
    "Pin is keyframed or captured; delete its keyframes or clear its captured "
    "deformation before replacing its operations"
)
OPS_CARRY_PIN_MOTION = (
    "These operations come from a keyframed or captured pin, whose motion "
    "stays with that pin"
)


CAPTURED_ROW_KEPT = (
    "This row is the pin's captured motion; remove it with Clear Deformation "
    "Cache"
)


def captured_row_refusal(pin_item, removed_types) -> str | None:
    """Why rows of *removed_types* cannot be removed from *pin_item*, or None.

    A capture is encoded only through the pin's EMBEDDED_MOVE row, so removing
    that row would keep the capture on the pin and stop it driving anything.
    """
    if pin_item.has_captured_anim and "EMBEDDED_MOVE" in removed_types:
        return CAPTURED_ROW_KEPT
    return None


class PinMotionRefusal(ValueError):
    """A set of operations that cannot replace a pin's."""


def pin_motion_refusal(pin_item, op_types) -> str | None:
    """Why operations of *op_types* cannot replace *pin_item*'s, or None.

    A keyframed or captured pin moves through its EMBEDDED_MOVE row, which
    points at keyframes or a capture of that pin only. Replacing the rows
    would drop the pin's motion, and copying the row would give another pin a
    motion it has no data for. A pin that follows a surface takes none.
    """
    from .pin_follow import PIN_FOLLOWS, follows

    if op_types and follows(pin_item):
        return PIN_FOLLOWS
    if pin_item.has_captured_anim or any(
        op.op_type == "EMBEDDED_MOVE" for op in pin_item.operations
    ):
        return PIN_HAS_OWN_MOTION
    if "EMBEDDED_MOVE" in op_types:
        return OPS_CARRY_PIN_MOTION
    return None


def apply_pin_operations(profile: dict, pin_item):
    """Apply operations from a profile dict to a PinVertexGroupItem.

    Raises PinMotionRefusal, writing nothing, when pin_motion_refusal does.
    """
    if "operations" not in profile:
        return
    refusal = pin_motion_refusal(
        pin_item, [op.get("op_type") for op in profile["operations"]]
    )
    if refusal is not None:
        raise PinMotionRefusal(refusal)
    pin_item.operations.clear()
    for op_data in profile["operations"]:
        op = pin_item.operations.add()
        for toml_key, prop_name in _OP_FIELDS.items():
            if toml_key in op_data:
                val = op_data[toml_key]
                if prop_name in _OP_VECTOR_FIELDS and isinstance(val, list):
                    val = tuple(val)
                setattr(op, prop_name, val)


def read_pin_profiles(object_group) -> dict:
    """Read all pin vertex groups on *object_group* into a profile dict.

    Per project-wide UUID-only identity rule, internal identity is
    ``(object_uuid, vg_name)``. The on-disk TOML table key uses the
    display identifier ``[obj_name][vg_name]`` purely for user
    readability; ``object_uuid`` and the vertex group name are embedded
    in the entry itself so :func:`apply_pin_profiles` can match by UUID
    even after object or VG renames.
    """
    from ..models.groups import decode_vertex_group_identifier

    result = {}
    for pin_item in object_group.pin_vertex_groups:
        entry = read_pin_operations(pin_item)
        # Embed stable identity (UUID + VG name) so apply-back is
        # robust to object/VG renames. Readable display key stays for
        # the TOML table name.
        entry["object_uuid"] = pin_item.object_uuid
        _, vg_name = decode_vertex_group_identifier(pin_item.name)
        if vg_name:
            entry["vg_name"] = vg_name
        result[pin_item.name] = entry
    return {"pins": result} if result else {}


def apply_pin_profiles(profile: dict, object_group) -> list[str]:
    """Apply all pin profiles back to *object_group*'s pin_vertex_groups.

    Match by ``(object_uuid, vg_name)`` — NEVER by display name —
    so renames never break profile apply. Falls back to display-name
    match only when the profile entry lacks a stored UUID (legacy
    profiles written before UUID embedding).

    Returns the pins left alone because pin_motion_refusal refused them.
    """
    from ..models.groups import decode_vertex_group_identifier

    kept: list[str] = []
    pins = profile.get("pins")
    if not pins:
        return kept
    # Build UUID-keyed index: (object_uuid, vg_name) -> pin_item.
    # vg_name is decoded from the display identifier; object_uuid is
    # the stable identity we trust.
    uuid_index = {}
    name_index = {}
    for item in object_group.pin_vertex_groups:
        _, vg_name = decode_vertex_group_identifier(item.name)
        if item.object_uuid and vg_name:
            uuid_index[(item.object_uuid, vg_name)] = item
        name_index[item.name] = item
    for pin_key, pin_data in pins.items():
        target = None
        obj_uuid = pin_data.get("object_uuid", "") if isinstance(pin_data, dict) else ""
        vg_name = pin_data.get("vg_name", "") if isinstance(pin_data, dict) else ""
        if obj_uuid and vg_name:
            target = uuid_index.get((obj_uuid, vg_name))
        # Legacy fallback: profile without embedded UUID
        if target is None:
            target = name_index.get(pin_key)
        if target is None:
            continue
        try:
            apply_pin_operations(pin_data, target)
        except PinMotionRefusal:
            # The pin keeps its own motion, as a padlocked parameter keeps
            # its value.
            kept.append(target.name)
    return kept


# The identifier the profile dropdowns give "no selection".
NO_PROFILE_SELECTION = "NONE"


def profile_entry_refusal(name: str) -> str:
    """Why a new profile entry cannot be saved under *name*, or "".

    The entry's name is what its dropdown lists and selects it by, so it is
    held to the rule every user-visible name is (``display_names``), and may
    not be the identifier the dropdowns use for no selection. The panel's
    Save dialogs and the MCP tool both ask here.
    """
    from .display_names import name_text_refusal

    refusal = name_text_refusal(iface_("The profile entry name"), name)
    if refusal:
        return refusal
    if name == NO_PROFILE_SELECTION:
        return iface_(
            "'{name}' is the identifier the profile dropdowns "
            "use for no selection, so an entry saved under that name could "
            "never be selected. Pick another name."
        ).format(name=NO_PROFILE_SELECTION)
    return ""


def save_profile_entry(path: str, entry_name: str, data: dict):
    """Save a profile entry to a TOML file, preserving other entries.

    If the file exists, updates/adds the entry. Otherwise creates a new file.
    The whole file is rendered and parsed back before anything is written,
    so a file this cannot rewrite raises ProfileFileError and stays as it is.
    It replaces the old one only once written (``replacing``): a write that
    fails raises OSError and leaves every entry that was there.
    """
    path = os.path.expanduser(path)
    profiles = load_profiles(path) if os.path.exists(path) else {}
    if entry_name not in profiles:
        refusal = profile_entry_refusal(entry_name)
        if refusal:
            raise ProfileFileError(f"{refusal}; nothing was written")
    profiles[entry_name] = data
    outside = sorted(k for k, v in profiles.items() if not isinstance(v, dict))
    if outside:
        raise ProfileFileError(
            f"{path} carries {', '.join(outside)} outside any [entry] table, "
            "which saving cannot keep; nothing was written"
        )
    text = _render_profiles(profiles)
    try:
        text.encode("utf-8")
        written = tomllib.loads(text)
    except (tomllib.TOMLDecodeError, UnicodeEncodeError) as e:
        raise ProfileFileError(
            f"profile '{entry_name}' cannot be written to {path} as TOML "
            f"that reads back ({e}); nothing was written"
        ) from e
    if set(written) != set(profiles):
        raise ProfileFileError(
            f"profile '{entry_name}' would not read back from {path}; "
            "nothing was written"
        )
    with replacing(path) as staged:
        with open(staged, "w", encoding="utf-8") as f:
            f.write(text)


def _render_profiles(profiles: dict) -> str:
    """The TOML text of *profiles*, one [entry] table each."""
    with io.StringIO() as f:
        for name, profile in profiles.items():
            name_tok = _toml_key(name)
            f.write(f"[{name_tok}]\n")
            for key, val in profile.items():
                if isinstance(val, list) and val and isinstance(val[0], dict):
                    continue  # Write arrays of tables after scalar fields
                f.write(f"{_toml_key(key)} = {_toml_value(val)}\n")
            # Write arrays of tables (e.g., operations, dyn_params)
            for key, val in profile.items():
                if isinstance(val, list) and val and isinstance(val[0], dict):
                    key_tok = _toml_key(key)
                    for item in val:
                        f.write(f"\n[[{name_tok}.{key_tok}]]\n")
                        for k, v in item.items():
                            if isinstance(v, list) and v and isinstance(v[0], dict):
                                continue  # Write nested arrays after scalar fields
                            f.write(f"{_toml_key(k)} = {_toml_value(v)}\n")
                        # Write nested arrays of tables (e.g., keyframes)
                        for k, v in item.items():
                            if isinstance(v, list) and v and isinstance(v[0], dict):
                                k_tok = _toml_key(k)
                                for sub_item in v:
                                    f.write(f"\n[[{name_tok}.{key_tok}.{k_tok}]]\n")
                                    for sk, sv in sub_item.items():
                                        f.write(f"{_toml_key(sk)} = {_toml_value(sv)}\n")
            f.write("\n")
        return f.getvalue()
