# File: core/compat/profiles.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Profile TOML files written for an older add-on. A profile is a file the
user wrote and keeps, so a documented name has to keep working."""

import sys

# Types a profile may name that the add-on no longer offers, per platform:
# "Local" became the platform's native connection, the same place
# ``scene_renames.migrate_retired_connection`` sends a saved .blend.
RETIRED_TYPES = {"Local": {"win32": "WIN_NATIVE", "darwin": "MAC_NATIVE"}}
_RETIRED_TYPE_DEFAULT = {"Local": "LINUX_NATIVE"}

# Connection keys for a field that no longer exists, per platform.
RETIRED_KEYS = {
    "local_path": {"win32": "win_native_path", "darwin": "mac_native_path"},
}
_RETIRED_KEY_DEFAULT = {"local_path": "linux_native_path"}

# Scene keys that were renamed, read under their current name.
RENAMED_SCENE_KEYS = {"use_frame_rate_in_output": "use_scene_fps"}


def retired_type(type_str: str):
    """The current type a retired profile type became, or ``None``."""
    platforms = RETIRED_TYPES.get(type_str)
    if platforms is None:
        return None
    return platforms.get(sys.platform, _RETIRED_TYPE_DEFAULT[type_str])


def retired_key_target(key: str) -> str:
    """The field a retired connection key is written to on this platform."""
    return RETIRED_KEYS[key].get(sys.platform, _RETIRED_KEY_DEFAULT[key])


def before_connection_fields(profile: dict, ssh_state) -> None:
    """A profile that names a GPU by number alone predates the GPU's UUID; a
    UUID left from another host would override the number."""
    if "solver_gpu" in profile and "solver_gpu_uuid" not in profile:
        ssh_state.solver_gpu_uuid = ""


def apply_retired_connection_keys(profile: dict, ssh_state) -> None:
    """Write each retired key to the field that replaced it.

    Applied whenever the profile carries it, and skipped only when the same
    profile also carries the current key, already written: every key of a
    profile is authoritative over what the panel held.
    """
    for key in RETIRED_KEYS:
        if key not in profile:
            continue
        target = retired_key_target(key)
        if target not in profile:
            setattr(ssh_state, target, profile[key])


def current_scene_profile(profile: dict) -> dict:
    """*profile* with each renamed scene key under its current name."""
    current = dict(profile)
    for old, new in RENAMED_SCENE_KEYS.items():
        if old in current and new not in current:
            current[new] = current.pop(old)
    return current


def pin_entry_by_name(pin_key: str, name_index: dict):
    """The pin a profile entry with no stored UUID means: the one with the
    entry's display name."""
    return name_index.get(pin_key)
