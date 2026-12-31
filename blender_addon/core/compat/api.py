# File: core/compat/api.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Calls a script or client written for an older add-on still makes.

Retired names are not listed to MCP clients, which read the tool list anew;
they are accepted from a caller that has them written down.
"""

import sys

from ...models.console import console

# tool -> retired argument -> (type, current name or "", what to say).
RETIRED_ARGUMENTS = {
    "set_pin_settings": {
        "included": (bool, "", "a pin's Include box never changed the solve"),
        "pin_stiffness": (float, "", "a held pin is exact; a soft one is set by pull_strength"),
    },
    "set_scene_parameters": {
        "contact_nnz": (int, "", "the solver sizes the contact matrix itself"),
        "use_frame_rate_in_output": (bool, "use_scene_fps", "it is named use_scene_fps"),
    },
    "set_bend_reference": {
        "enable": (bool, "", "Rest Angle From Reference Geometry on the group turns references on"),
    },
}

# Retired tool -> the tool that does its work.
_NATIVE = {"win32": "connect_win_native", "darwin": "connect_mac_native"}
RETIRED_TOOLS = {
    "connect_local": _NATIVE.get(sys.platform, "connect_linux_native"),
    "get_groups": "get_active_groups",
}


def current_tool(name: str) -> str:
    """The tool a caller naming *name* means."""
    return RETIRED_TOOLS.get(name, name)


def current_arguments(tool: str, args: dict) -> dict:
    """*args* of *tool* with each retired argument renamed or left out, said on
    the console."""
    retired = RETIRED_ARGUMENTS.get(tool)
    if not retired or not set(args) & set(retired):
        return args
    current = dict(args)
    for name, (_, new, why) in retired.items():
        if name not in current:
            continue
        value = current.pop(name)
        if new:
            current.setdefault(new, value)
            console.write(f"[compat] {tool}: '{name}' is read as '{new}': {why}")
        else:
            console.write(f"[compat] {tool}: '{name}' is left out: {why}")
    return current


def operator_parameters(tool: str) -> dict:
    """Extra parameters the ``zozo_contact_solver`` operator of *tool* takes,
    as the add-on's operator builder describes its own."""
    return {
        name: (kind, None, False)
        for name, (kind, _, _) in RETIRED_ARGUMENTS.get(tool, {}).items()
    }


# Scene keys published scripts name that are not settings of this add-on,
# each with the reason. A force field is evaluated exactly at every vertex,
# so nothing sizes, spaces, samples or bounds it; a script naming one of
# these is told so rather than stopped by a bare "not found".
RETIRED_SCENE_PARAMS = {
    key: ("force fields are evaluated exactly at every vertex, with no sampled box, "
          "spacing, time samples or size limit, and an animated or parented field is "
          "sampled at every solve frame; delete the line")
    for key in ("force_field_padding", "force_field_spacing",
                "force_field_time_samples", "force_field_max_mb")
}


def refuse_retired_param(key: str) -> None:
    why = RETIRED_SCENE_PARAMS.get(key)
    if why is not None:
        raise AttributeError(f"solver.param.{key} is not a setting: {why}")
