# File: handlers/stitch_lines.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP handlers for Stitch Lines. Thin adapters over
# ``mesh_ops.stitch_line_ops``; the points, curve or edges are named in the
# call, so nothing has to be drawn or selected.

from typing import Literal

import bpy  # pyright: ignore

from ...core.uuid_registry import object_named
from ._press import press_on
from ..decorators import MCPError, mcp_handler
from ..tool_steps import run_steps_over_redraws


def _mesh(name: str):
    obj = object_named(name)
    if obj is None:
        raise MCPError(f"Object '{name}' not found in scene")
    if obj.type != "MESH":
        raise MCPError(f"Object '{name}' is not a mesh")
    return obj


def _call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except ValueError as exc:
        raise MCPError(str(exc)) from None


def _ops():
    from ...mesh_ops import stitch_line_ops

    return stitch_line_ops


def _line_arguments(object_name, points=None, curve_name="", edges=None, **values):
    curve = None
    if curve_name:
        curve = bpy.data.objects.get(curve_name)
        if curve is None:
            raise MCPError(f"Object '{curve_name}' not found in scene")
    return (bpy.context.scene, _mesh(object_name)), {
        "points": points if points not in (None, "", []) else None, "curve": curve,
        "runs": edges if edges not in (None, "", []) else None, **values}


def _notes(obj) -> list:
    """The panel's status lines of *obj*, as the replies carry them."""
    from ...ui.dynamics import status_notes

    note = status_notes.stitch_line_note(bpy.context.scene, obj)
    return [] if note is None else [status_notes.note_dict(note)]


def check_stitch_line(object_name, **arguments):
    """Refuse what add_stitch_line would, writing nothing."""
    args, values = _line_arguments(object_name, **arguments)
    _call(_ops().check_line, *args, **values)


# [feature] tool:add_stitch_line
@mcp_handler
def add_stitch_line(
    object_name: str,
    points: list[list[float]] | str | None = None,
    curve_name: str = "",
    edges: list[list[int]] | str | None = None,
    closed: bool = False,
    name: str = "",
    preset: Literal["TOPSTITCH", "GATHER", "ELASTIC", "BONING"] = "TOPSTITCH",
    stretch: float | None = None,
    bend: float | None = None,
    shorten: float | None = None,
    color: list[float] | None = None,
):
    """Add a line of thread to a mesh: edges with a stiffness of their own.

    Give exactly one of points, curve_name or edges. With points or a curve, the mesh is cut so that edges follow the line: vertices are added and existing vertex numbers stay. That is refused on a sewn or snapped object, in Edit Mode, or while it has a simulation cache. With edges, the mesh does not change.
    Also refused during a bake, capture, encode, Render Animation or Resolve Intersections run.

    Args:
        object_name: Name of the mesh.
        points: World points on the surface, in order, as [[x, y, z], ...] or text such as "0,0,0; 1,0,0".
        curve_name: Name of a curve object lying on the surface.
        edges: Runs of vertex numbers along existing edges, as [[0, 1, 2]] or text such as "0,1,2; 7,8".
        closed: True joins the last point to the first.
        name: Name of the line. A line of that name is replaced. Empty picks a new name.
        preset: Kind of thread: TOPSTITCH, GATHER, ELASTIC or BONING.
        stretch: Thread stiffness, replacing the preset's.
        bend: Bend stiffness, replacing the preset's.
        shorten: Part of its length the thread pulls in (0 to 0.5), replacing the preset's.
        color: Color of the line in the viewport, [r, g, b] in [0, 1]. Omitted, a new line gets the default and a replaced one keeps its own.
    """
    args, values = _line_arguments(
        object_name, points, curve_name, edges, closed=bool(closed), name=name, preset=preset,
        stretch=stretch, bend=bend, shorten=shorten,
        color=color)
    try:
        item, count = yield from run_steps_over_redraws(
            "Draw Stitch Line", lambda *_run: _ops().add_line_steps(*args, **values))
    except ValueError as exc:
        raise MCPError(str(exc)) from None
    obj = args[1]
    return {
        "message": f"Added stitch line '{item.name}' to {obj.name}: {count} edges",
        "line": item.name,
        "edge_count": count,
        "vertex_count": len(obj.data.vertices),
        "notes": _notes(obj),
    }


# [node] stitch_line
# [feature] tool:set_stitch_line
@mcp_handler
def set_stitch_line(
    object_name: str,
    line: str,
    preset: Literal["", "TOPSTITCH", "GATHER", "ELASTIC", "BONING"] = "",
    stretch: float | None = None,
    bend: float | None = None,
    shorten: float | None = None,
    new_name: str = "",
    color: list[float] | None = None,
):
    """Change the thread of a stitch line. Omitted arguments stay as they are.

    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.

    Args:
        object_name: Name of the mesh.
        line: Name of the line, as list_stitch_lines reports it.
        preset: Kind of thread (TOPSTITCH, GATHER, ELASTIC, BONING), setting all three values.
        stretch: Thread stiffness.
        bend: Bend stiffness.
        shorten: Part of its length the thread pulls in (0 to 0.5).
        new_name: A new name for the line.
        color: Color of the line in the viewport, [r, g, b] in [0, 1].
    """
    ops = _ops()
    if not preset and stretch is None and bend is None and shorten is None and not new_name and color is None:
        raise MCPError("Nothing to set: give a preset, a value, a color or a new name")
    if preset:
        base = _call(ops.values_of, preset, stretch, bend, shorten)
        stretch, bend, shorten = base
    obj = _mesh(object_name)
    item = _call(ops.set_line, bpy.context.scene, obj, line,
                 stretch=stretch, bend=bend, shorten=shorten, new_name=new_name, color=color)
    return {
        "message": f"Stitch line '{item.name}' updated",
        "line": item.name,
        "stretch": item.stretch,
        "bend": item.bend,
        "shorten": item.shorten,
        "color": list(item.color),
        "notes": _notes(obj),
    }


# [feature] tool:remove_stitch_line
@mcp_handler
def remove_stitch_line(object_name: str, line: str):
    """Make the edges of a stitch line plain cloth. The mesh keeps its vertices.

    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.

    Args:
        object_name: Name of the mesh.
        line: Name of the line, as list_stitch_lines reports it.
    """
    count = _call(_ops().remove_line, bpy.context.scene, _mesh(object_name), line)
    return {"message": f"Removed stitch line '{line}'", "edge_count": count}


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_stitch_lines
@mcp_handler
def list_stitch_lines(object_name: str):
    """List the stitch lines of a mesh: name, thread values, edges and length.

    notes holds the panel's status lines, such as lines on a mesh outside a Shell group.

    Args:
        object_name: Name of the mesh.
    """
    obj = _mesh(object_name)
    return {"lines": _ops().describe(obj), "notes": _notes(obj)}


# [node] action.select_stitch_line
# [feature] tool:select_stitch_line
@mcp_handler
def select_stitch_line(object_name: str, line: str):
    """Select in Edit Mode the edges of one stitch line, as the panel's Select button does.

    The object becomes the active object and enters Edit Mode.

    Args:
        object_name: Name of the cloth mesh.
        line: Name of the line, as list_stitch_lines reports it.
    """
    from ...core.op_reports import hearing

    obj = _mesh(object_name)
    index = next((i for i, item in enumerate(obj.ppf_stitch_lines) if item.name == line), None)
    if index is None:
        raise MCPError(f"'{object_name}' has no stitch line '{line}'; see list_stitch_lines")
    with hearing() as said:
        press_on(obj, bpy.ops.object.stitch_line_select, said, "The line could not be selected", index=index)
    return {"message": f"Selected stitch line '{line}' of '{object_name}'"}
