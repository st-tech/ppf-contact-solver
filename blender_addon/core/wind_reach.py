# File: core/wind_reach.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Which groups the scene's wind does not move.

Wind reaches the solver as air drag, which it puts on a vertex through the area
and normal of the faces around it. A rod and a sand grain have no face, so
neither the Wind setting nor a Wind force field moves them.
"""

from __future__ import annotations

# The group types whose vertices are on no face.
FACELESS_TYPES = ("ROD", "SAND")

WARNING = ("Wind does not move these rod and sand groups: {groups}. It pushes on faces, "
           "and they have none")


def scene_blows(scene, state) -> bool:
    """Whether the Wind setting is above nothing, at some key where it has keys."""
    from .scene_schedule import key_frames, value_at

    frames = key_frames(scene, "WIND")
    if not frames:
        return float(state.wind_strength) != 0.0
    return any(value_at(scene, state, "wind_strength", frame) != 0.0 for frame in frames)


def fields_reach(scene, state, group_uuid: str) -> bool:
    """Whether a Wind force field of the scene acts on the group."""
    from ..models.force_field_targets import target_group_uuids
    from .force_field import field_objects

    for obj in field_objects(scene, state):
        if obj.field.type == "WIND" and obj.field.strength != 0.0:
            reached = target_group_uuids(state, obj)
            if reached is None or group_uuid in reached:
                return True
    return False


def faceless_groups(scene) -> list:
    """The active rod and sand groups that hold an object to simulate."""
    from ..models.groups import iterate_active_object_groups

    return [g for g in iterate_active_object_groups(scene)
            if g.object_type in FACELESS_TYPES and any(a.included for a in g.assigned_objects)]


def unmoved_in_scene(scene) -> list:
    """The names of the groups the wind of *scene* would not move."""
    from ..models.groups import get_addon_data

    groups = faceless_groups(scene)
    if not groups:
        return []
    state = get_addon_data(scene).state
    blows = scene_blows(scene, state)
    return [g.name for g in groups if blows or fields_reach(scene, state, g.uuid)]


def quoted(names) -> str:
    return ", ".join(f"'{name}'" for name in names)
