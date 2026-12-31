# File: stitch_lines.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Stitch Lines of an object: a row each, naming the edges of the mesh that
# carry its ``line_id`` (``core/stitch_lines.ATTRIBUTE``).

import bpy  # pyright: ignore

from bpy.props import (  # pyright: ignore
    CollectionProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    StringProperty,
)

from ..core import stitch_lines
from .groups import invalidate_overlays


def _redraw(_self, _context):
    invalidate_overlays()


def _own_name(self, _context):
    """The tools find a line by its name, so no two of an object share one."""
    others = [item.name for item in self.id_data.ppf_stitch_lines if item.line_id != self.line_id]
    name = self.name.strip() or next(
        f"Line {k}" for k in range(1, len(others) + 2) if f"Line {k}" not in others)
    if name != self.name:
        # A tool strips the name it looks a line up by.
        self.name = name
    elif self.name in others:
        base, n = self.name, 2
        while f"{base} {n}" in others:
            n += 1
        self.name = f"{base} {n}"


class StitchLineItem(bpy.types.PropertyGroup):
    # [feature] prop:StitchLineItem.line_id
    line_id: IntProperty(options={"HIDDEN"})  # pyright: ignore
    # The path the line was cut along (``stitch_line_ops._drawn_along_of``), empty for
    # one made of existing edges: the same path again leaves the mesh alone.
    # [feature] prop:StitchLineItem.drawn_along
    drawn_along: StringProperty(options={"HIDDEN"})  # pyright: ignore
    # Its length then, in the object's coordinates: shorter now, it has lost edges.
    # [feature] prop:StitchLineItem.path_length
    path_length: FloatProperty(options={"HIDDEN"})  # pyright: ignore
    # [node] stitch_line.name
    # [feature] prop:StitchLineItem.name
    name: StringProperty(name="Name", description="Name of the stitch line", update=_own_name)  # pyright: ignore
    # [node] stitch_line.color
    # [feature] prop:StitchLineItem.color
    color: FloatVectorProperty(  # pyright: ignore
        name="Color", description="Color of the line in the viewport",
        subtype="COLOR", size=3, min=0.0, max=1.0, default=(1.0, 0.35, 0.1), update=_redraw,
    )
    # [node] stitch_line.stretch
    # [feature] prop:StitchLineItem.stretch
    stretch: FloatProperty(  # pyright: ignore
        name="Stretch",
        description="Stiffness of the thread along the line: the Young's Modulus of a 1 cm wide strip, in the units the cloth uses",
        min=0.0, max=stitch_lines.MAX_STIFFNESS, default=10000.0,
    )
    # [node] stitch_line.bend
    # [feature] prop:StitchLineItem.bend
    bend: FloatProperty(  # pyright: ignore
        name="Bend",
        description="How strongly the line resists curving, in a rod's Bend units for a 1 cm strip of the cloth",
        min=0.0, max=stitch_lines.MAX_STIFFNESS, default=10.0,
    )
    # [node] stitch_line.shorten
    # [feature] prop:StitchLineItem.shorten
    shorten: FloatProperty(  # pyright: ignore
        name="Pull",
        description="How much shorter than drawn the thread wants to be. It puckers the cloth along the line",
        subtype="FACTOR", min=0.0, max=stitch_lines.MAX_SHORTEN, default=0.01, precision=3,
    )


def register():
    bpy.utils.register_class(StitchLineItem)
    bpy.types.Object.ppf_stitch_lines = CollectionProperty(type=StitchLineItem)
    bpy.types.Object.ppf_stitch_lines_index = IntProperty(
        name="Selected Stitch Line",
        description="The row picked in the list. Click a row to pick it",
        default=0, options=set())


def unregister():
    del bpy.types.Object.ppf_stitch_lines_index
    del bpy.types.Object.ppf_stitch_lines
    bpy.utils.unregister_class(StitchLineItem)
