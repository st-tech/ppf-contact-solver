# File: flow_view.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""The Flow View: how the fetched air of the Fluid Simulator is drawn."""

from typing import Optional

import bpy  # pyright: ignore

from ...models.groups import get_addon_data
from ..decorators import MCPError, ValidationError, mcp_handler
from ._helpers import holds, refuse_unshown

# Argument -> the scene property it writes.
_SETTINGS = {
    "show": "flow_view_show",
    "kind": "flow_view_kind",
    "quantity": "flow_view_quantity",
    "axis": "flow_view_axis",
    "position": "flow_view_position",
    "density": "flow_view_density",
    "opacity": "flow_view_opacity",
    "auto_range": "flow_view_auto_range",
    "largest_value": "flow_view_top",
    "show_grid": "fluid_grid_show",
    "tracer_release": "flow_tracer_release",
    "tracer_object": "flow_tracer_object",
    "tracer_steady": "flow_tracer_steady",
    "tracer_frame": "flow_tracer_frame",
    "tracer_count": "flow_tracer_count",
    "tracer_life": "flow_tracer_life",
    "tracer_trail": "flow_tracer_trail",
}


def _settings(state) -> dict:
    return {name: getattr(state, prop) for name, prop in _SETTINGS.items()}


def _unshown(state, given: dict) -> list:
    """``(settings, when they are shown, how to get there)`` of those the panels
    do not draw as things stand once *given* is written."""
    def now(name):
        return given.get(name, getattr(state, _SETTINGS[name]))

    kind, tracers = now("kind"), now("kind") == "TRACERS"
    # The Fluid Simulator panel draws the slice's place too while Show Grid is on.
    sliced = (kind not in ("STREAMLINES", "TRACERS") or (tracers and now("tracer_release") == "SLICE")
              or now("show_grid"))
    of_tracers = ("tracer_release", "tracer_steady", "tracer_count", "tracer_life", "tracer_trail")
    return [(keys, when, remedy) for keys, shown, when, remedy in (
            (("quantity",), kind == "SLICE", "for SLICE", "pass kind SLICE"),
            (("opacity",), kind == "SLICE", "for SLICE", "pass kind SLICE"),
            (("density",), kind in ("STREAMLINES", "ARROWS"), "for STREAMLINES and ARROWS",
             "pass kind STREAMLINES or ARROWS"),
            (("axis", "position"), sliced, "for a view with a slice or Show Grid",
             "pass kind ARROWS, SLICE or CELLS, TRACERS with tracer_release SLICE, or show_grid true"),
            (of_tracers, tracers, "for TRACERS", "pass kind TRACERS"),
            (("tracer_object",), tracers and now("tracer_release") == "BOX", "for tracers released from a BOX",
             "pass kind TRACERS and tracer_release BOX"),
            (("tracer_frame",), tracers and not now("tracer_steady"), "for tracers released at one frame",
             "pass kind TRACERS and tracer_steady false"),
            (("auto_range", "largest_value"), kind != "CELLS", "for a kind other than CELLS",
             "pass another kind")) if not shown]


def hidden_settings(state, given: dict) -> set:
    """The settings nothing draws once *given* is written."""
    return {key for keys, _, _ in _unshown(state, given) for key in keys}


def _refuse_hidden(state, given: dict) -> None:
    """Refuse a setting the panels do not draw as things stand after the call."""
    for keys, when, remedy in _unshown(state, given):
        refuse_unshown(
            [key for key in keys if key in given and not holds(state, _SETTINGS[key], given[key])],
            when, remedy + ", which the same call may")


def _work_row(extent) -> dict:
    from ...core.fluid_frame import CELLS
    from ...core.fluid_grid import BYTES_PER_CELL

    work = extent.work
    return {
        "last_iterations": work.last_iterations, "most_iterations": work.most_iterations,
        "last_residual": work.last_residual, "most_residual": work.most_residual,
        "solves_cut_short": work.cut_short, "seconds_per_step": work.seconds,
        "cells": work.blocks * CELLS,
        "memory_bytes": work.blocks * CELLS * BYTES_PER_CELL,
        "cells_by_size": [{"cell_size": extent.cell * 2 ** level, "cells": int(n) * CELLS}
                          for level, n in enumerate(extent.by_level) if n],
    }


def _tracers_row(state) -> dict | None:
    from ...core import fluid_cache
    from ...ui.dynamics import flow_tracers

    if state.flow_view_kind != "TRACERS" or not fluid_cache.listing().frames:
        return None
    try:
        trace = flow_tracers.wanted(bpy.context.scene, state)
    except flow_tracers.TracerError as e:
        return {"error": str(e)}
    return {"frames_done": len(trace.moments), "frames": len(trace.frames),
            "going_on": trace.running, "error": ""}


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_flow_view_settings
@mcp_handler
def get_flow_view_settings():
    """Report the Flow View's settings and the fetched air it draws.

    `air` lists each simulator with the largest speed (m/s) and pressure (Pa) over the fetched frames.
    `work` in each tells how the solver did in the fetched frames.
    `last_iterations`, `last_residual` (relative) and `cells` are the last frame's.
    `memory_bytes` is what those cells took.
    `slice_at` is where the slice cuts that simulator's air, in meters along the slice's axis.
    `cells_by_size` leaves out the cells in still air.
    `most_iterations` and `most_residual` are the largest.
    `solves_cut_short` counts the pressure solves that stopped at max_iterations.
    `seconds_per_step` is the time a step took.
    `shown_frame` is the timeline frame drawn now: the current one, the nearest earlier one fetched, or null.
    `tracers` tells how far the tracers are followed: frames done and of how many, whether it goes on, and why not.
    """
    from ...core import fluid_cache
    from ...core.fluid_view import solver_plane
    from ...ui.dynamics.overlay_geometry.flow_view import settings_view, solver_frame

    scene = bpy.context.scene
    state = get_addon_data(scene).state
    try:
        sims = fluid_cache.load_scene()
        extents = fluid_cache.extents()
    except (OSError, ValueError, fluid_cache.FluidCacheError) as e:
        raise MCPError(f"The fetched air cannot be read: {e}") from e
    view = settings_view(state)

    def slice_at(extent):
        if extent.lower is None:
            return None
        return float(solver_plane(extent.lower, extent.upper, view.axis, view.position)[2])

    wanted = solver_frame(scene, state)
    shown = fluid_cache.shown_frame(wanted)
    start = scene.frame_current - wanted
    return {
        "settings": _settings(state),
        "air": [
            {"name": name, "cell_size": sims.cell_size[k],
             **{f"largest_{q}": v for q, v in extents[k].tops.items()},
             "slice_at": slice_at(extents[k]),
             "work": _work_row(extents[k])}
            for k, name in enumerate(sims.names) if k in extents
        ] if sims else [],
        "fetched_frames": [n + start for n in fluid_cache.listing().frames],
        "shown_frame": None if shown is None else shown + start,
        "tracers": _tracers_row(state),
    }


# [feature] tool:set_flow_view_settings
@mcp_handler
def set_flow_view_settings(
    show: Optional[bool] = None,
    kind: Optional[str] = None,
    quantity: Optional[str] = None,
    axis: Optional[str] = None,
    position: Optional[float] = None,
    density: Optional[float] = None,
    opacity: Optional[float] = None,
    auto_range: Optional[bool] = None,
    largest_value: Optional[float] = None,
    show_grid: Optional[bool] = None,
    tracer_release: Optional[str] = None,
    tracer_object: Optional[str] = None,
    tracer_steady: Optional[bool] = None,
    tracer_frame: Optional[int] = None,
    tracer_count: Optional[int] = None,
    tracer_life: Optional[int] = None,
    tracer_trail: Optional[int] = None,
):
    """Set how the viewport draws the fetched air of the Fluid Simulator.

    Only passed settings change; none reaches the solver.
    See the result with save_flow_pictures.

    Args:
        show: Draw the air.
        kind: STREAMLINES, ARROWS on a slice, SLICE (colors on a slice), CELLS or TRACERS.
            CELLS cuts the simulator's cells by a slice. TRACERS are points that go with the air. A slice also draws the outline of the objects it cuts.
        quantity: What the colors of SLICE show: SPEED, PRESSURE or VORTICITY.
        axis: Axis the slice faces along: X, Y or Z.
        position: Where the slice cuts the air along that axis, 0 to 1.
        density: How many lines or arrows to draw: 1 is the usual number, 2 twice as many.
        opacity: How solid the colors of SLICE are, 0 to 1.
        auto_range: Let the last color stand for the largest value of the fetched frames.
        largest_value: What the last color stands for. Refused while auto_range is on.
        show_grid: Draw the starting cells of the simulator picked in the panel, cut by the same slice. No simulation is needed. get_fluid_grid gives the numbers. To pick another simulator, pass fluid_sim to set_viewport_preview.
        tracer_release: Where TRACERS start: OBJECTS (around the objects that move), SLICE (the part of the slice around the objects) or BOX.
        tracer_object: Name of the object whose box they start in, for BOX. It must not be animated.
        tracer_steady: Release new tracers as others end. False releases all at tracer_frame.
        tracer_frame: Timeline frame of that single release.
        tracer_count: How many tracers each simulator has at a time, up to 5000.
        tracer_life: Frames a tracer lives.
        tracer_trail: Frames of its way each tracer shows as a line, up to 120.
    """
    given = {
        "show": show, "kind": kind, "quantity": quantity, "axis": axis,
        "position": position, "density": density, "opacity": opacity, "auto_range": auto_range,
        "largest_value": largest_value, "show_grid": show_grid,
        "tracer_release": tracer_release, "tracer_object": tracer_object, "tracer_steady": tracer_steady,
        "tracer_frame": tracer_frame, "tracer_count": tracer_count, "tracer_life": tracer_life,
        "tracer_trail": tracer_trail,
    }
    given = {name: value for name, value in given.items() if value is not None}
    if not given:
        raise MCPError("Nothing to set: pass one or more of " + ", ".join(_SETTINGS))
    state = get_addon_data(bpy.context.scene).state
    if largest_value is not None and given.get("auto_range", state.flow_view_auto_range):
        raise ValidationError(
            "largest_value is read only while auto_range is off: pass auto_range "
            "false, which the same call may")
    _refuse_hidden(state, given)
    box = given.get("tracer_object")
    if box and box != state.flow_tracer_object and bpy.context.scene.objects.get(box) is None:
        raise ValidationError(f"Object '{box}' not found in scene")
    for name, value in given.items():
        setattr(state, _SETTINGS[name], value)
    return {
        "message": f"Updated {len(given)} Flow View settings",
        "settings": _settings(state),
    }


# [feature] tool:look_at_flow_slice
@mcp_handler
def look_at_flow_slice(back: bool = False):
    """Turn the 3D view straight onto the Flow View's slice, with the objects in the middle.

    From above for a slice across Z, from the front for Y, from the right for X.

    Args:
        back: Go back to the view before.
    """
    from ...ui.dynamics.flow_picture import look_refusal, looks_at_slice

    looking = looks_at_slice(bpy.context)
    if back and not looking:
        raise MCPError("The 3D view was not turned onto a slice, so there is no view to go back to")
    # Turning onto the slice again goes back first, so what refuses the turn
    # is asked before the view is moved.
    if looking and not back:
        refusal = look_refusal(bpy.context)
        if refusal:
            raise MCPError(refusal)
    if looking:
        bpy.ops.flow.look_at_slice()
    if not back:
        bpy.ops.flow.look_at_slice()
    return {"message": "The 3D view is back" if back else "The 3D view looks at the slice",
            "looks_at_slice": looks_at_slice(bpy.context)}


# [feature] tool:save_flow_pictures
@mcp_handler
def save_flow_pictures(filepath: str = "", animation: bool = True):
    """Save the 3D view with the Flow View, its legend and time, as pictures or a movie.

    The size, frame range and file format are those of the scene's Output properties.
    Needs a window, so Blender run with --background refuses it.

    Args:
        filepath: Where to save. The frame number and file extension are added as for a render.
            Absolute, '~' for home, or '//' beside a saved .blend. Empty uses the Output properties' path.
        animation: Save the whole frame range. False saves the current frame.
    """
    from ..deferred import Press
    from ._helpers import output_path

    if filepath:
        filepath = output_path(filepath)
    target = filepath or bpy.context.scene.render.filepath
    status = yield Press(bpy.ops.flow.save_pictures, filepath=filepath, animation=animation)
    if "FINISHED" not in status:
        raise MCPError("Saving the flow was canceled")
    return {"message": f"Saved the flow to {bpy.path.abspath(target)}, with the frame number "
                       "and file extension added as for a render",
            "filepath": bpy.path.abspath(target)}
