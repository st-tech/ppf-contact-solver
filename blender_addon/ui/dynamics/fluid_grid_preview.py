# File: fluid_grid_preview.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Show Grid: the grid the Fluid Simulator would start with, for the picked
# simulator and the objects where they are now. `core/fluid_grid.py` works the
# grid out, this module reads the scene for it and keeps the last answer, which
# the viewport, the panel and the MCP tool share.
#
# The meshes are read again only after an object changed, and the grid is built
# again only when their triangles or a setting it depends on did.

from __future__ import annotations

from dataclasses import dataclass

import bpy  # pyright: ignore
import numpy as np

from ...core import fluid_grid
from ...core.fluid_sim import cell_choice, surface_objects, surfaces
from ...models import fluid_sims as model
from ...models.groups import get_addon_data

# Counts the changes of any object's place or shape.
_changes = [0]
_meshes: dict = {}      # {"key", "value"} of the last `surfaces`
_answer: dict = {}      # {"settings", "meshes", "value"} of the last Preview


@dataclass
class Preview:
    grid: fluid_grid.Grid | None = None
    # How the cell size was chosen, where the triangles set it.
    choice: fluid_grid.Choice | None = None
    box: tuple | None = None        # of the objects, with some room around
    error: str = ""


@bpy.app.handlers.persistent
def _on_change(scene, depsgraph=None):
    if depsgraph is None:
        return
    for update in depsgraph.updates:
        if isinstance(update.id, bpy.types.Object) and (
                update.is_updated_geometry or update.is_updated_transform):
            _changes[0] += 1
            return


@bpy.app.handlers.persistent
def _forget(*_):
    _changes[0] += 1
    _meshes.clear()
    _answer.clear()


_HANDLERS = (("depsgraph_update_post", _on_change), ("frame_change_post", _on_change),
             ("load_post", _forget), ("undo_post", _forget), ("redo_post", _forget))


def _kept(store: dict, key, make):
    if store.get("key") != key:
        store.clear()
        store.update(key=key, value=make())
    return store["value"]


def _surfaces(context, sim, groups):
    """The triangles *sim* sees, read again when they may have changed."""
    # Which objects are read, in which part: it follows the group types, the
    # visibility and the starting frame, none of which counts in `_changes`.
    key = (context.scene.name, sim.uuid, _changes[0], context.scene.frame_current,
           tuple(tuple(obj.session_uid for obj in part)
                 for part in surface_objects(context, sim, groups)))
    return _kept(_meshes, key, lambda: surfaces(context, sim, groups))


def preview(context, sim) -> Preview:
    """The starting grid of *sim*, from the last answer where nothing changed."""
    groups = model.influenced_groups(context.scene, sim)
    try:
        meshes = _surfaces(context, sim, groups)
    except (RuntimeError, ValueError) as e:
        return Preview(error=str(e))
    settings = (sim.cell_from, sim.cell_size, sim.cells_per_edge, sim.smallest_cell,
                sim.object_share, sim.max_cells, sim.surface_cells, sim.levels)
    # Moving a camera or an object the simulator never sees reads the meshes
    # again and finds the same triangles.
    held = _answer.get("meshes")
    if _answer.get("settings") != settings or (
            held is not meshes and not all(map(np.array_equal, held, meshes))):
        _answer.clear()
        _answer.update(settings=settings, value=_build(sim, *meshes))
    _answer["meshes"] = meshes
    return _answer["value"]


def _build(sim, influenced, emitters, walls) -> Preview:
    everything = np.concatenate([influenced, emitters])
    within = everything if len(everything) else walls
    if not len(within):
        return Preview()
    lower, upper = within.min(axis=(0, 1)), within.max(axis=(0, 1))
    room = 0.1 * float((upper - lower).max())
    box = (lower - room, upper + room)
    choice = cell_choice(sim, influenced, emitters, walls)
    if choice is not None and choice.grid.fits:
        return Preview(choice.grid, choice, box)
    if choice is None and sim.cell_from == "TRIANGLE":
        return Preview(box=box)
    cell = sim.cell_size if choice is None else choice.cell
    return Preview(fluid_grid.build(everything, cell, sim.max_cells, sim.surface_cells,
                                    sim.levels, walls=walls), choice, box)


def shown(context) -> Preview | None:
    """The preview the viewport draws now, or None while Show Grid is off or no
    simulator is picked."""
    state = get_addon_data(context.scene).state
    sim = model.active_sim(state)
    if not state.fluid_grid_show or sim is None:
        return None
    return preview(context, sim)


def register():
    for name, handler in _HANDLERS:
        getattr(bpy.app.handlers, name).append(handler)


def unregister():
    for name, handler in _HANDLERS:
        handlers = getattr(bpy.app.handlers, name)
        if handler in handlers:
            handlers.remove(handler)
    _meshes.clear()
    _answer.clear()
