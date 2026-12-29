# File: handlers/angle_maps.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP handlers for Rest Angle Maps. Thin adapters over
# ``mesh_ops.angle_map_ops``.

from typing import Literal

import bpy  # pyright: ignore

from ..decorators import MCPError, mcp_handler
from .stitch_lines import _call, _mesh


def _ops():
    from ...mesh_ops import angle_map_ops

    return angle_map_ops


def _notes(obj) -> list:
    """The panel's status lines of *obj*, as the replies carry them."""
    from ...ui.dynamics import status_notes

    note = status_notes.angle_map_note(bpy.context.scene, obj)
    return [] if note is None else [status_notes.note_dict(note)]


def check_rest_angle_map(object_name, **arguments):
    """Refuse what add_rest_angle_map would, writing nothing."""
    _call(_ops().check_map, bpy.context.scene, _mesh(object_name), **arguments)


def check_rest_angle_map_removal(object_name):
    """Refuse what remove_rest_angle_map would, writing nothing."""
    _call(_ops().check_removal, bpy.context.scene, _mesh(object_name))


# [feature] tool:add_rest_angle_map
@mcp_handler
def add_rest_angle_map(
    object_name: str,
    source_type: Literal["RANDOM", "VERTEX_GROUP", "EDGE_ATTRIBUTE"] = "RANDOM",
    source_name: str = "",
    name: str = "",
    strength: float = 1.0,
    height: float | None = None,
    size: float | None = None,
    seed: int = 0,
    elongation: float = 1.0,
    direction: float = 0.0,
    mask: str = "",
    keep_folds: bool = True,
    enabled: bool = True,
    strength_keys: list[list[float]] | None = None,
):
    """Add a rest angle map to a shell's mesh, so that the cloth rests wrinkled instead of flat.

    The map adds an angle to each edge's rest angle. Several maps of an object add up. RANDOM makes smooth wrinkles from height, size and seed. VERTEX_GROUP raises the cloth by the painted weight times height. EDGE_ATTRIBUTE reads degrees from a float attribute on edges, positive toward the face normals.
    A strength that is full at the start makes the cloth swing; keys from 0 over about a second avoid that. Keys are refused at Transfer with Bend Plasticity on.
    The reply holds the map as made, with the height and size that were chosen.
    Its notes warn of maps that have no effect, such as outside a Shell group.
    Refused in Edit Mode, and during a bake, capture, encode, Render Animation or Resolve Intersections run. Keys are refused on an object that shares its action with another.

    Args:
        object_name: Name of the mesh.
        source_type: Where the angles come from.
        source_name: The vertex group or the edge attribute. Not used by RANDOM.
        name: Name of the map. A map of that name is replaced, keys too. Empty picks a new name.
        strength: How much of the map is used.
        height: Height of the wrinkles, or of weight 1, in world units. Omitted, RANDOM takes a twentieth of size and VERTEX_GROUP 0.004.
        size: Distance from one wrinkle to the next, in world units, at least four mean edges of the mesh. RANDOM only. Omitted, a size the mesh can show: five mean edges, or 0.08 on a finer mesh.
        seed: Another seed gives other wrinkles. RANDOM only.
        elongation: How many times longer the wrinkles are than wide. RANDOM only. Above 1 the mesh needs a UV map.
        direction: Which way long wrinkles run, in degrees in the UV map: 0 along U, 90 along V. Used when elongation is above 1.
        mask: Vertex group that limits the map. Empty is everywhere.
        keep_folds: True leaves edges with a fold line at their own angle.
        enabled: False keeps the map without using it.
        strength_keys: Strength over time as [[frame, strength], ...], straight between keys. Replaces strength.
    """
    obj = _mesh(object_name)
    chosen = {k: v for k, v in (("height", height), ("size", size)) if v is not None}
    k = _call(_ops().add_map, bpy.context.scene, obj, name=name, strength_keys=strength_keys,
              source_type=source_type, source_name=source_name, strength=strength,
              seed=seed, elongation=elongation, direction=direction, mask=mask, keep_folds=keep_folds, enabled=enabled, **chosen)
    made = _ops().describe(obj)[k]
    return {"message": f"Added rest angle map '{made['name']}' to {obj.name}", "map": made["name"], **made, "notes": _notes(obj)}


# [node] rest_angle_map
# [feature] tool:set_rest_angle_map
@mcp_handler
def set_rest_angle_map(
    object_name: str,
    map_name: str,
    source_type: Literal["RANDOM", "VERTEX_GROUP", "EDGE_ATTRIBUTE"] | None = None,
    source_name: str | None = None,
    strength: float | None = None,
    height: float | None = None,
    size: float | None = None,
    seed: int | None = None,
    elongation: float | None = None,
    direction: float | None = None,
    mask: str | None = None,
    keep_folds: bool | None = None,
    enabled: bool | None = None,
    strength_keys: list[list[float]] | None = None,
    new_name: str = "",
):
    """Change a rest angle map. Omitted arguments stay as they are.

    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.

    Args:
        object_name: Name of the mesh.
        map_name: Name of the map, as list_rest_angle_maps reports it.
        source_type: Where the angles come from.
        source_name: The vertex group or the edge attribute.
        strength: How much of the map is used, at every frame. Removes its keys.
        height: Height of the wrinkles, or of weight 1.
        size: Distance from one wrinkle to the next.
        seed: Another seed gives other wrinkles.
        elongation: How many times longer the wrinkles are than wide.
        direction: Which way long wrinkles run, in degrees in the UV map.
        mask: Vertex group that limits the map. Empty is everywhere.
        keep_folds: True leaves edges with a fold line at their own angle.
        enabled: False keeps the map without using it.
        strength_keys: Strength over time as [[frame, strength], ...]. Replaces its keys; [] removes them and leaves the highest as the strength.
        new_name: A new name for the map.
    """
    given = {k: v for k, v in dict(
        source_type=source_type, source_name=source_name, strength=strength, height=height, size=size,
        seed=seed, elongation=elongation, direction=direction, mask=mask, keep_folds=keep_folds, enabled=enabled).items() if v is not None}
    if not given and strength_keys is None and not new_name:
        raise MCPError("Nothing to set: give a value, strength_keys or a new name")
    obj = _mesh(object_name)
    k = _call(_ops().set_map, bpy.context.scene, obj, map_name, new_name=new_name, strength_keys=strength_keys, **given)
    return {"message": f"Rest angle map '{obj.ppf_angle_maps[k].name}' updated", **_ops().describe(obj)[k], "notes": _notes(obj)}


# [node] rest_angle_map.strength
# [feature] tool:key_rest_angle_map
@mcp_handler
def key_rest_angle_map(object_name: str, map_name: str, frame: int, strength: float):
    """Key the strength of a rest angle map at a frame. It runs straight between keys.

    Key one map down and another up over the same frames to change from one to the other.
    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.

    Args:
        object_name: Name of the mesh.
        map_name: Name of the map, as list_rest_angle_maps reports it.
        frame: Blender frame.
        strength: How much of the map is used there.
    """
    count = _call(_ops().key_map, bpy.context.scene, _mesh(object_name), map_name, frame, strength)
    return {"message": f"Keyed '{map_name}' at frame {frame}", "key_count": count}


# [feature] tool:remove_rest_angle_map
@mcp_handler
def remove_rest_angle_map(object_name: str, map_name: str):
    """Remove a rest angle map and its keys.

    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.

    Args:
        object_name: Name of the mesh.
        map_name: Name of the map, as list_rest_angle_maps reports it.
    """
    _call(_ops().remove_map, bpy.context.scene, _mesh(object_name), map_name)
    return {"message": f"Removed rest angle map '{map_name}'"}


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_rest_angle_maps
@mcp_handler
def list_rest_angle_maps(object_name: str):
    """List the rest angle maps of a mesh with their settings. strength is null for a map with strength_keys.

    notes holds the panel's status lines, such as maps on a mesh outside a Shell group.

    Args:
        object_name: Name of the mesh.
    """
    obj = _mesh(object_name)
    return {"maps": _ops().describe(obj), "notes": _notes(obj)}
