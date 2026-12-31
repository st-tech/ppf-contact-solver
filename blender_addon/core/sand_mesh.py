# File: core/sand_mesh.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Sand members that are not particle meshes.

A Sand group is solved as one grain per vertex, and its faces and edges are
not part of the solve. Adding an object to a Sand group asks for a particle
mesh, but a group given that type after its objects were added holds whatever
was in it: the grains fall apart and drag the faces with them. It still
transfers and runs, as it always has, so it is said instead of refused.
"""

from __future__ import annotations

WARNING = ("Sand simulates each vertex as a separate grain, so the faces of these meshes "
           "come apart: {names}. Use Convert To Solid Particle Mesh")


def has_surface(obj) -> bool:
    """Whether *obj* carries faces or edges that grains would pull apart."""
    return (obj is not None and obj.type == "MESH" and obj.data is not None
            and (len(obj.data.polygons) > 0 or len(obj.data.edges) > 0))


def members_of(group) -> list:
    """The names of *group*'s included members that have a surface."""
    from .uuid_registry import resolve_assigned

    if group.object_type != "SAND":
        return []
    return [a.name for a in group.assigned_objects
            if a.included and has_surface(resolve_assigned(a))]


def members_in_scene(scene) -> list:
    """The same of every active group of *scene*."""
    from ..models.groups import iterate_active_object_groups

    return [name for g in iterate_active_object_groups(scene) for name in members_of(g)]


def quoted(names) -> str:
    return ", ".join(f"'{name}'" for name in names)
