# File: fluid_sim.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP tools for the scene's fluid simulators: what the Fluid Simulator panel
# adds, sets and removes. A group picks its simulator with the ``fluid_sim``
# parameter of set_group_material_properties.

from typing import Optional

import bpy  # pyright: ignore

from ..decorators import MCPError, ValidationError, mcp_handler, refuse_unreadable_name
from ._helpers import holds, refuse_unshown
from ...models import fluid_sims as model
from ...models import nozzle
from ...models.groups import get_addon_data


def _state():
    return get_addon_data(bpy.context.scene).state


def _sim(name: str):
    state = _state()
    sim = model.sim_by_name(state, name)
    if sim is None:
        there = ", ".join(f"'{s.name}'" for s in state.fluid_sims) or "none"
        raise MCPError(f"There is no fluid simulator '{name}'. The scene has: {there}.")
    return sim


def _values(owner, keys) -> dict:
    from ...core.float_text import decimal_floats

    out = {}
    for key in keys:
        value = getattr(owner, key)
        vector = hasattr(value, "__len__") and not isinstance(value, str)
        out[key] = decimal_floats(list(value) if vector else value)
    return out


def _emitter_row(sim, emitter) -> dict:
    obj = model.emitter_object(emitter)
    # What the panel warns of under a nozzle's speed.
    from ...ui.dynamics.fluid_grid_preview import surface_cell

    across = None
    if obj is not None and emitter.aim == "OBJECT":
        across = nozzle.cells_across(sim, obj, surface_cell(bpy.context, sim))
    return {"object": model.emitter_name(emitter), **_values(emitter, model.EMITTER_SETTINGS),
            "cells_across": across,
            "problem": model.emitter_problem(bpy.context.scene, emitter),
            "idle": model.emitter_is_idle(emitter)}


def _sim_row(sim) -> dict:
    groups = model.influenced_groups(bpy.context.scene, sim)
    return {"name": sim.name, **_values(sim, model.SETTINGS),
            "groups": [{"uuid": g.uuid, "name": g.name} for g in groups],
            "emitters": [_emitter_row(sim, e) for e in sim.emitters]}


def hidden_settings(cell_from: str) -> tuple:
    """The panel draws Cell Size, or the three limits of the smallest triangle."""
    if cell_from == "TRIANGLE":
        return ("cell_size",)
    return ("cells_per_edge", "smallest_cell", "object_share")


def _refuse_taken_name(name: str, sim=None) -> None:
    other = model.sim_by_name(_state(), name)
    if other is not None and other != sim:
        raise ValidationError(f"A fluid simulator is named '{name}' already.")


def _write(owner, values: dict) -> None:
    for key, value in values.items():
        if value is not None:
            setattr(owner, key, value)


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_fluid_sims
@mcp_handler
def list_fluid_sims():
    """List the scene's fluid simulators: air that pushes the objects and is pushed by them.

    Each has its settings, the ``groups`` that picked it, and its ``emitters``, the mesh objects that blow air.
    An emitter's ``idle`` is true while it moves no air. That is when it has no velocity (no speed, with aim OBJECT) and nothing moves its object.
    With aim OBJECT, ``cells_across`` is how many cells the opening is wide, null where the triangles set the cell size. They are the cells the solver would use, coarser than cell_size where max_cells does not hold it. Under 8, the jet may come out in stripes, and under 1 it may blow no air.
    An emitter's ``problem`` says why Transfer would refuse it, and is empty for one that can be sent. Transfer also refuses a mesh that is not closed or changes its shape during the simulation.
    ``groups_without_sim`` names the groups that Transfer refuses for the simulator they picked, and why.
    """
    from ...models.groups import iterate_active_object_groups

    problems = [{"uuid": g.uuid, "name": g.name, "fluid_sim": model.influence_name(g),
                 "problem": model.influence_problem(g)}
                for g in iterate_active_object_groups(bpy.context.scene) if model.influence_problem(g)]
    sims = [_sim_row(sim) for sim in _state().fluid_sims]
    return {"fluid_sims": sims, "count": len(sims), "groups_without_sim": problems}


# [node] fluid_sim
# [feature] tool:add_fluid_sim
@mcp_handler
def add_fluid_sim(name: str = ""):
    """Add a fluid simulator to the scene, with the default settings.

    Change them with set_fluid_sim, blow air with set_fluid_emitter, and let it influence a group with the ``fluid_sim`` parameter of set_group_material_properties. Transfer again afterwards.

    Args:
        name: Its name, which no other simulator may have. Empty picks a free one.
    """
    if name:
        refuse_unreadable_name("name", name)
        _refuse_taken_name(name)
    sim = model.add_sim(_state(), name)
    return {"message": f"Added fluid simulator '{sim.name}'", **_sim_row(sim)}


# [feature] tool:set_fluid_sim
@mcp_handler
def set_fluid_sim(
    name: str,
    new_name: Optional[str] = None,
    cell_from: Optional[str] = None,
    cell_size: Optional[float] = None,
    cells_per_edge: Optional[float] = None,
    smallest_cell: Optional[float] = None,
    object_share: Optional[float] = None,
    max_cells: Optional[int] = None,
    air_density: Optional[float] = None,
    wind: Optional[list[float]] = None,
    vorticity: Optional[float] = None,
    detail: Optional[float] = None,
    surface_cells: Optional[int] = None,
    levels: Optional[int] = None,
    rebuild_every: Optional[int] = None,
    max_iterations: Optional[int] = None,
    residual: Optional[float] = None,
    residual_speed: Optional[float] = None,
    sweeps: Optional[int] = None,
    stop_unsolved: Optional[bool] = None,
    two_way: Optional[bool] = None,
):
    """Change the settings of a fluid simulator. A setting left out keeps its value.

    Args:
        name: Name of the simulator, as list_fluid_sims gives it.
        new_name: A new name. The groups that picked the simulator keep it.
        cell_from: What sets the size of the smallest cells: VALUE (cell_size) or TRIANGLE (the smallest triangles of the objects, within smallest_cell and object_share).
        cell_size: Size of the smallest cells of air, in scene units. Smaller shows finer swirls and takes longer. Read with VALUE.
        cells_per_edge: With TRIANGLE: cells along the edge of the smallest triangles, slivers left out.
        smallest_cell: With TRIANGLE: the cells never get smaller than this, in scene units.
        object_share: With TRIANGLE: most of max_cells the grid around the objects may take at the start, from 0.05 to 0.9. The cells are made larger until it holds.
        max_cells: Most cells it may use. Past it, quiet regions take larger cells.
        air_density: Weight of the air, in kg/m^3. Heavier air pushes the objects harder.
        wind: Velocity [x, y, z] of the air at the start and far away, in m/s along Blender's world axes.
        vorticity: Strengthens small swirls, from 0 to 1.
        detail: How readily the moving air gets smaller cells, from 0.1 to 10. 4 gives about one size smaller.
        surface_cells: Cells of the smallest size kept on each side of an object's surface, from 3 to 64.
        levels: Most cell sizes the grid may use, each twice the one before, from 1 to 11.
        rebuild_every: Steps between two rebuilds of the grid, from 1 to 100.
        max_iterations: Most iterations of each step's pressure solve, from 1 to 10000.
        residual: The pressure solve ends when its error is this part of what it started from, from 0.000001 to 0.1.
        residual_speed: The pressure solve also ends when the flow still left into a cell is below this in the mean, in m/s. 0 turns it off.
        sweeps: Smoothing sweeps on each level of the pressure solver's cycle, from 1 to 16.
        stop_unsolved: True ends the simulation when a pressure solve reaches max_iterations before its residual. False goes on.
        two_way: False lets the objects move the air without feeling it.
    """
    sim = _sim(name)
    values = {"cell_from": cell_from, "cell_size": cell_size, "cells_per_edge": cells_per_edge,
              "smallest_cell": smallest_cell, "object_share": object_share,
              "max_cells": max_cells, "air_density": air_density, "wind": wind,
              "vorticity": vorticity, "detail": detail, "surface_cells": surface_cells,
              "levels": levels, "rebuild_every": rebuild_every,
              "max_iterations": max_iterations, "residual": residual, "residual_speed": residual_speed,
              "sweeps": sweeps, "stop_unsolved": stop_unsolved,
              "two_way": two_way}
    if new_name is None and all(v is None for v in values.values()):
        raise ValidationError("Nothing to set: give at least one setting to change")
    from_triangles = (sim.cell_from if cell_from is None else cell_from) == "TRIANGLE"
    hidden = hidden_settings(sim.cell_from if cell_from is None else cell_from)
    refuse_unshown(
        [key for key in hidden if values[key] is not None and not holds(sim, key, values[key])],
        "while cell_from is " + ("VALUE" if from_triangles else "TRIANGLE"),
        "pass cell_from " + ("VALUE" if from_triangles else "TRIANGLE") + ", which the same call may")
    if new_name is not None:
        refuse_unreadable_name("new_name", new_name)
        _refuse_taken_name(new_name, sim)
    _write(sim, values)
    if new_name is not None:
        sim.name = new_name
    return {"message": f"Updated fluid simulator '{sim.name}'", **_sim_row(sim)}


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_fluid_grid
@mcp_handler
def get_fluid_grid(name: str):
    """Report the grid a fluid simulator would start with, for the objects where they are now. Needs no simulation.

    ``cell_size`` is the smallest cell, and ``held_by`` the rule that decided it when the triangles set it: TRIANGLE, SMALLEST_CELL or MAX_CELLS. ``sizes`` lists the cells of each size.
    The moving air makes the grid two to three times as large, up to max_cells. ``coarser_objects`` is true when max_cells does not hold the small cells around the objects, so the solver would give the objects larger ones.

    Args:
        name: Name of the simulator, as list_fluid_sims gives it.
    """
    from ...ui.dynamics import fluid_grid_preview as grids

    sim = _sim(name)
    found = grids.preview(bpy.context, sim)
    if found.error:
        raise MCPError(f"The grid cannot be worked out: {found.error}")
    if found.grid is None:
        raise MCPError(f"Fluid simulator '{name}' influences no object and has no emitter that "
                       "blows from the starting frame, so there is nothing to build a grid around")
    grid = found.grid
    return {"cell_size": grid.cell * 2 ** grid.rough,
            "held_by": found.choice.rule if found.choice else "VALUE",
            "cells": grid.cells, "memory_bytes": grid.bytes, "max_cells": sim.max_cells,
            "memory_bytes_at_max_cells": grid.bytes_with(sim.max_cells),
            "coarser_objects": grid.rough > 0, "fits": grid.fits,
            "sizes": [{"cell_size": grid.cell * 2 ** level, "cells": int(n) * 512}
                      for level, n in enumerate(grid.by_level) if n]}


# [node] fluid_sim
# [feature] tool:remove_fluid_sim
@mcp_handler
def remove_fluid_sim(name: str):
    """Remove a fluid simulator and its emitters. The emitters' objects stay in the scene.

    Transfer refuses a group that still names it; ``groups`` lists those. Pick another simulator there, or an empty one.

    Args:
        name: Name of the simulator, as list_fluid_sims gives it.
    """
    sim = _sim(name)
    groups = [{"uuid": g.uuid, "name": g.name} for g in model.influenced_groups(bpy.context.scene, sim)]
    state = _state()
    model.remove_sim(state, list(state.fluid_sims).index(sim))
    return {"message": f"Removed fluid simulator '{name}'", "groups": groups}


def _refuse_empty_window(emitter, start: Optional[int], end: Optional[int]) -> None:
    """Refuse a window that ends before it starts, with the values the emitter
    keeps (a new one's are the property defaults) for those the call leaves out."""
    from ...ui.state_types import FluidEmitterItem

    def kept(key):
        if emitter is not None:
            return getattr(emitter, key)
        return FluidEmitterItem.bl_rna.properties[key].default

    start = kept("frame_start") if start is None else start
    end = kept("frame_end") if end is None else end
    if end <= start:
        raise ValidationError(f"frame_end {end} must come after frame_start {start}")


# [feature] tool:set_fluid_emitter
@mcp_handler
def set_fluid_emitter(
    fluid_sim: str,
    object_name: str,
    velocity: Optional[list[float]] = None,
    use_frame_range: Optional[bool] = None,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
    aim: Optional[str] = None,
    speed: Optional[float] = None,
):
    """Make a mesh object blow air into a fluid simulator, or change how it does.

    The air inside it moves at its velocity, plus the object's own motion. With aim OBJECT it moves at its speed along the object's own Z axis instead. At rest and with no velocity it does nothing.
    The object must be a closed mesh outside every dynamics group. It may move, turn and scale, and nothing collides with it. A setting left out keeps its value, or its default on a new emitter.

    Args:
        fluid_sim: Name of the simulator, as list_fluid_sims gives it.
        object_name: Name of the mesh object. One that is not an emitter yet becomes one.
        velocity: Speed [x, y, z] at which the air is blown out, in m/s along Blender's world axes, while aim is WORLD. The object's own motion is added to it.
        use_frame_range: Blow only from frame_start to frame_end. Off blows during the whole simulation.
        frame_start: Frame at which it starts to blow, while use_frame_range is on.
        frame_end: Frame at which it stops, while use_frame_range is on.
        aim: WORLD blows at ``velocity``. OBJECT blows at ``speed`` along the object's own Z axis, turning with it.
        speed: Speed in m/s along the object's own Z axis, while aim is OBJECT.
    """
    sim = _sim(fluid_sim)
    index = model.find_emitter(sim, object_name)
    there = sim.emitters[index] if index >= 0 else None
    values = {"aim": aim, "speed": speed, "velocity": velocity,
              "use_frame_range": use_frame_range, "frame_start": frame_start, "frame_end": frame_end}
    if there is not None and all(v is None for v in values.values()):
        raise ValidationError("Nothing to set: give at least one setting to change")
    # The panel draws the velocity or the speed, as the aim says.
    aimed = aim if aim is not None else there.aim if there is not None else "WORLD"
    hidden, other = ("speed", "OBJECT") if aimed != "OBJECT" else ("velocity", "WORLD")
    refuse_unshown(
        [hidden] if values[hidden] is not None
        and (there is None or not holds(there, hidden, values[hidden])) else [],
        f"while aim is {other}", f"pass aim {other}, which the same call may")
    limited = there.use_frame_range if there is not None and use_frame_range is None else use_frame_range
    if not limited:
        refuse_unshown(
            [key for key in ("frame_start", "frame_end") if values[key] is not None
             and (there is None or not holds(there, key, values[key]))],
            "while use_frame_range is on", "pass use_frame_range true, which the same call may")
    elif frame_start is not None or frame_end is not None or use_frame_range is not None:
        _refuse_empty_window(there, frame_start, frame_end)
    if there is None:
        obj = bpy.context.scene.objects.get(object_name)
        if obj is None:
            raise MCPError(f"Object '{object_name}' not found in scene")
        try:
            there = model.add_emitter(bpy.context.scene, sim, obj)
        except ValueError as e:
            raise MCPError(str(e)) from None
    _write(there, values)
    return {"message": f"'{object_name}' blows air into '{sim.name}'", **_emitter_row(sim, there)}


# [node] fluid_emitter, action.add_air_nozzle
# [feature] tool:add_air_nozzle
@mcp_handler
def add_air_nozzle(
    fluid_sim: str,
    shape: str = "ROUND",
    radius: Optional[float] = None,
    width: Optional[float] = None,
    height: Optional[float] = None,
    length: Optional[float] = None,
    speed: float = 5.0,
    location: Optional[list[float]] = None,
    direction: Optional[list[float]] = None,
    name: str = "Air Nozzle",
):
    """Make a nozzle that blows air into a fluid simulator, and select it.

    It is a new closed mesh whose origin is the middle of its opening. It is an emitter with aim OBJECT, so moving and turning it aims the air. The mesh blocks nothing.
    The opening should be 8 cells of the simulator or more across, else the jet may come out in stripes.

    Args:
        fluid_sim: Name of the simulator, as list_fluid_sims gives it.
        shape: ROUND or SLOT.
        radius: Radius of a round opening. Left out, 0.05. Not for a slot.
        width: Width of a slot. Left out, 0.1. Not for a round opening.
        height: Height of a slot. Left out, 0.02. Not for a round opening.
        length: Length of the body behind the opening. Left out, 6 times the simulator's cell_size setting.
        speed: Speed in m/s at which it blows.
        location: Where the middle of the opening is [x, y, z]. Left out, the 3D cursor.
        direction: Where it blows [x, y, z] in Blender's world axes. Left out, +X.
        name: Name of the new object.
    """
    sim = _sim(fluid_sim)
    for key, value in (("location", location), ("direction", direction)):
        if value is not None and len(value) != 3:
            raise ValidationError(f"{key} takes three numbers")
    refuse_unreadable_name("name", name)
    sizes = {"radius": radius, "width": width, "height": height}
    unread = ("radius",) if shape.upper() == "SLOT" else ("width", "height")
    given = [key for key in unread if sizes[key] is not None]
    if given and shape.upper() in ("ROUND", "SLOT"):
        raise ValidationError(f"{', '.join(given)}: not a size of a {shape.upper()} nozzle. "
                              "Nothing was written.")
    try:
        obj = nozzle.add_nozzle(
            bpy.context, sim, shape=shape, length=length, speed=speed, location=location,
            direction=direction, name=name,
            **{key: value for key, value in sizes.items() if value is not None})
    except ValueError as e:
        raise MCPError(str(e)) from None
    emitter = sim.emitters[model.find_emitter(sim, obj.name)]
    return {"message": f"'{obj.name}' blows air into '{sim.name}'", **_emitter_row(sim, emitter)}


def _nozzle(fluid_sim: str, object_name: str):
    """The object of an emitter the viewport's nozzle tools work on."""
    sim = _sim(fluid_sim)
    index = model.find_emitter(sim, object_name)
    obj = model.emitter_object(sim.emitters[index]) if index >= 0 else None
    if obj is None:
        raise MCPError(f"'{object_name}' is not an emitter of '{sim.name}'")
    if sim.emitters[index].aim != "OBJECT":
        raise MCPError(f"'{object_name}' blows at a world velocity, so its own axis aims "
                       "nothing; set_fluid_emitter with aim OBJECT first")
    return obj


# [node] fluid_emitter, action.aim_air_nozzle
# [feature] tool:aim_air_nozzle
@mcp_handler
def aim_air_nozzle(fluid_sim: str, object_name: str, point: list[float]):
    """Turn an emitter with aim OBJECT so that its own Z axis, along which it blows, points at a place.

    Args:
        fluid_sim: Name of the simulator, as list_fluid_sims gives it.
        object_name: Name of the emitter's object.
        point: Where to aim [x, y, z] in the world.
    """
    obj = _nozzle(fluid_sim, object_name)
    if len(point) != 3:
        raise ValidationError("point takes three numbers")
    try:
        nozzle.aim_at(bpy.context, obj, point)
    except ValueError as e:
        raise MCPError(str(e)) from None
    return {"message": f"'{object_name}' aims at {point}"}


# [node] fluid_emitter, action.resize_air_nozzle
# [feature] tool:resize_air_nozzle
@mcp_handler
def resize_air_nozzle(fluid_sim: str, object_name: str, radius: float, axis: str = "X"):
    """Set the size of the opening of an emitter with aim OBJECT, as dragging its radius handle does.

    The object is scaled along its own X and Y alike, so a slot keeps its shape.

    Args:
        fluid_sim: Name of the simulator, as list_fluid_sims gives it.
        object_name: Name of the emitter's object.
        radius: Half the width of the opening along the axis, above 0.
        axis: X or Y, the axis of the opening whose half width the radius is.
    """
    obj = _nozzle(fluid_sim, object_name)
    if axis.strip().upper() not in ("X", "Y"):
        raise ValidationError("axis is X or Y")
    try:
        nozzle.resize(bpy.context, obj, "XY".index(axis.strip().upper()), radius)
    except ValueError as e:
        raise MCPError(str(e)) from None
    sim = _sim(fluid_sim)
    return {"message": f"Resized '{object_name}'",
            **_emitter_row(sim, sim.emitters[model.find_emitter(sim, object_name)])}


# [node] fluid_emitter
# [feature] tool:remove_fluid_emitter
@mcp_handler
def remove_fluid_emitter(fluid_sim: str, object_name: str):
    """Stop an object from blowing air into a fluid simulator. The object stays in the scene.

    Args:
        fluid_sim: Name of the simulator, as list_fluid_sims gives it.
        object_name: Name of the emitter's object, as list_fluid_sims gives it.
    """
    sim = _sim(fluid_sim)
    index = model.find_emitter(sim, object_name)
    if index < 0:
        raise MCPError(f"'{object_name}' is not an emitter of '{sim.name}'")
    model.remove_emitter(sim, index)
    return {"message": f"'{object_name}' no longer blows air into '{sim.name}'"}
