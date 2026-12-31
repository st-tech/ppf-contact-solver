# File: angle_maps.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Rest Angle Maps of an object: a row each. The maps add up, and the
# strength of each may be keyframed (``core/angle_maps.py``).

import bpy  # pyright: ignore

from bpy.props import (  # pyright: ignore
    BoolProperty,
    CollectionProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)

from .enum_props import EnumProperty

SOURCES = (
    ("RANDOM", "Random Wrinkles", "Smooth random wrinkles all over the cloth"),
    ("VERTEX_GROUP", "Vertex Group", "The painted weight raises the cloth, so its edges fold"),
    ("EDGE_ATTRIBUTE", "Edge Attribute", "A float attribute on edges gives each angle in degrees"),
)


def _keep_apart(self, _context):
    """The tools find a map by its name, so no two of an object share one."""
    others = {m.name for m in self.id_data.ppf_angle_maps if m.as_pointer() != self.as_pointer()}
    base = self.name.strip() or "Map"
    name, n = base, 1
    while name in others:
        n += 1
        name = f"{base} {n}"
    if name != self.name:
        self.name = name


class RestAngleMapItem(bpy.types.PropertyGroup):
    # Only the strength is read over time, so the others take no keys.
    # [node] rest_angle_map.name
    # [feature] prop:RestAngleMapItem.name
    name: StringProperty(name="Name", description="Name of the map", options=set(), update=_keep_apart)  # pyright: ignore
    # [node] rest_angle_map.enabled
    # [feature] prop:RestAngleMapItem.enabled
    enabled: BoolProperty(  # pyright: ignore
        name="Enabled", description="Use this map in the simulation", default=True, options=set())
    # [node] rest_angle_map.source_type
    # [feature] prop:RestAngleMapItem.source_type
    source_type: EnumProperty(  # pyright: ignore
        name="Source", description="Where the angles come from", items=SOURCES, default="RANDOM", options=set())
    # [node] rest_angle_map.source_name
    # [feature] prop:RestAngleMapItem.source_name
    source_name: StringProperty(  # pyright: ignore
        name="Name of Source", description="The vertex group or the edge attribute the angles come from",
        options=set())
    # [node] rest_angle_map.strength
    # [feature] prop:RestAngleMapItem.strength
    strength: FloatProperty(  # pyright: ignore
        name="Strength",
        description="How much of the map is used. Key it to fade the map in or out, or from one map to another",
        min=0.0, max=10.0, soft_max=1.0, default=1.0, precision=3)
    # [node] rest_angle_map.height
    # [feature] prop:RestAngleMapItem.height
    height: FloatProperty(  # pyright: ignore
        name="Height", description="How high the wrinkles stand, from valley to crest. For a vertex group, "
        "how far weight 1 is raised. Negative turns them over",
        min=-10.0, max=10.0, default=0.004, precision=4, step=0.1, options=set())
    # [node] rest_angle_map.size
    # [feature] prop:RestAngleMapItem.size
    size: FloatProperty(  # pyright: ignore
        name="Size", description="Distance from one wrinkle to the next, at least four edges of the mesh",
        min=0.0001, max=1000.0, default=0.08, precision=4, step=1.0, options=set())
    # [node] rest_angle_map.seed
    # [feature] prop:RestAngleMapItem.seed
    seed: IntProperty(  # pyright: ignore
        name="Seed", description="Another seed gives other wrinkles", min=0, default=0, options=set())
    # [node] rest_angle_map.elongation
    # [feature] prop:RestAngleMapItem.elongation
    elongation: FloatProperty(  # pyright: ignore
        name="Elongation", description="How many times longer the wrinkles are than wide, along Direction. "
        "Above 1 it needs a UV map",
        min=1.0, max=20.0, soft_max=6.0, default=1.0, precision=2, options=set())
    # [node] rest_angle_map.direction
    # [feature] prop:RestAngleMapItem.direction
    direction: FloatProperty(  # pyright: ignore
        name="Direction", description="Which way long wrinkles run, in degrees in the UV map: "
        "0 along U, 90 along V",
        min=-180.0, max=180.0, default=0.0, precision=1, step=100, options=set())
    # [node] rest_angle_map.mask
    # [feature] prop:RestAngleMapItem.mask
    mask: StringProperty(  # pyright: ignore
        name="Mask", description="Vertex group that limits the map: 1 is all of it, 0 is none. Empty is everywhere",
        options=set())
    # [node] rest_angle_map.keep_folds
    # [feature] prop:RestAngleMapItem.keep_folds
    keep_folds: BoolProperty(  # pyright: ignore
        name="Keep Fold Lines", description="Leave edges with a fold line at their own angle",
        default=True, options=set())


def register():
    bpy.utils.register_class(RestAngleMapItem)
    bpy.types.Object.ppf_angle_maps = CollectionProperty(type=RestAngleMapItem)
    bpy.types.Object.ppf_angle_maps_index = IntProperty(
        name="Selected Angle Map",
        description="The row picked in the list. Click a row to pick it",
        default=0, options=set())


def unregister():
    del bpy.types.Object.ppf_angle_maps_index
    del bpy.types.Object.ppf_angle_maps
    bpy.utils.unregister_class(RestAngleMapItem)
