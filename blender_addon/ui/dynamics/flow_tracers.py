# File: flow_tracers.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The tracers of the Flow View: reads their settings, has `core/fluid_traces.py`
# follow them beside the interface, and puts what is done on the graphics card.
# Nothing here reads a frame.

import bpy  # pyright: ignore
import gpu  # pyright: ignore
import numpy as np

from gpu_extras.batch import batch_for_shader  # pyright: ignore

from ...core import fluid_cache, fluid_traces, fluid_view
from ...core.fluid_frame import blender_to_solver_axes
from ...core.fluid_tracer import Settings
from ...core.timer_failures import report_timer_failure
from ...core.utils import redraw_all_windows
from ...i18n.text import iface_

_POINT_SIZE = 5.0


class TracerError(ValueError):
    """Why no tracer can be drawn, in words for the panel."""


def _moves(obj) -> bool:
    """Whether the timeline may move *obj*, or what it hangs on."""
    while obj is not None:
        data = obj.animation_data
        if obj.constraints or data is not None and (data.action or data.drivers or data.nla_tracks):
            return True
        obj = obj.parent
    return False


def _box(state) -> tuple:
    """The box of the picked object: a corner and its three edges, solver axes."""
    name = state.flow_tracer_object
    obj = bpy.context.scene.objects.get(name) if name else None
    if obj is None:
        raise TracerError(
            iface_("No object is named {name}. Pick another one to release from.").format(name=name)
            if name else iface_("Pick the object whose box the tracers start in."))
    if _moves(obj):
        raise TracerError(iface_("{name} is animated. Tracers start in a box that stays.").format(name=name))
    if obj.type == "EMPTY":
        r = obj.empty_display_size
        low, high = np.full(3, -r), np.full(3, r)
    else:
        corners = np.array(obj.bound_box)
        low, high = corners.min(axis=0), corners.max(axis=0)
    world = np.array(obj.matrix_world)
    corner = world[:3, :3] @ low + world[:3, 3]
    edges = (world[:3, :3] * (high - low)).T
    return tuple(blender_to_solver_axes(np.concatenate([corner[None], edges])).ravel().tolist())


def _settings(scene, state) -> tuple:
    """``(simulator, Settings)`` of each simulator that has air."""
    from .overlay_geometry.flow_view import solver_frame

    common = {
        "release": state.flow_tracer_release, "count": state.flow_tracer_count,
        "life": state.flow_tracer_life, "steady": state.flow_tracer_steady,
    }
    if not state.flow_tracer_steady:
        common["at_frame"] = (state.flow_tracer_frame - scene.frame_current
                              + solver_frame(scene, state))
    if state.flow_tracer_release == "BOX":
        common["box"] = _box(state)
    out = []
    for sim, e in sorted(fluid_cache.extents().items()):
        if e.lower is None:
            continue
        if state.flow_tracer_release == "SLICE":
            common["plane"] = fluid_view.solver_plane(
                e.lower, e.upper, "XYZ".index(state.flow_view_axis), state.flow_view_position)[:2]
        out.append((sim, Settings(**common)))
    return tuple(out)


def wanted(scene, state):
    """The trace the settings ask for, begun if there is none. Raises
    `TracerError` where there can be none."""
    frames = fluid_cache.signatures()
    if any(mark is None for _, mark in frames):
        raise TracerError(iface_(
            "These frames were fetched before tracers were added. Fetch the animation once more."))
    trace = fluid_traces.want(fluid_cache.directory(), frames, _settings(scene, state))
    if trace.error:
        raise TracerError(trace.error)
    if trace.running and not bpy.app.timers.is_registered(_watch):
        bpy.app.timers.register(_watch, first_interval=0.1, persistent=True)
    return trace


def _watch():
    """Timer: redraw as the tracers get on, until they are done."""
    try:
        return _look()
    except Exception as e:  # noqa: BLE001 - reported, and tried again
        report_timer_failure("flow tracers", e)
        return 1.0


def _look():
    trace = fluid_traces.current()
    if trace is None:
        return None
    if not fluid_cache.listing().frames:
        fluid_traces.forget()       # cleared, or another file
        return None
    now = len(trace.moments), trace.running
    if now != trace.seen:
        trace.seen = now
        redraw_all_windows("VIEW_3D")
    return 0.3 if trace.running else None


def key(scene, state, shown: int):
    """What the drawing of the tracers at solver frame *shown* depends on."""
    try:
        trace = wanted(scene, state)
    except TracerError as e:
        return str(e)
    return trace.serial, trace.index(shown), state.flow_tracer_trail


def ready(scene, state) -> bool:
    """Whether the tracers of the frame shown are done, or there are none to
    wait for."""
    from .overlay_geometry.flow_view import solver_frame

    shown = fluid_cache.shown_frame(solver_frame(scene, state))
    return state.flow_view_kind != "TRACERS" or shown is None or (
        wanted(scene, state).index(shown) >= 0)


def note(state) -> str:
    """How far the tracers are, while they are not done."""
    trace = fluid_traces.current()
    if state.flow_view_kind != "TRACERS" or trace is None or not trace.running:
        return ""
    return iface_("Following tracers: {done} of {all} frames").format(
        done=len(trace.moments), all=len(trace.frames))


def build(scene, state, shown: int):
    """The ``FlowDrawing`` of the tracers at solver frame *shown*."""
    from .overlay_geometry.flow_view import FlowDrawing, settings_view

    try:
        trace = wanted(scene, state)
    except TracerError as e:
        return FlowDrawing(error=str(e))
    top = settings_view(state).top
    if top is None:
        top = fluid_view.automatic_top("speed", (), [e.tops for e in fluid_cache.extents().values()])
    lines, line_colors, points, point_colors = fluid_traces.trails(
        trace, shown, state.flow_tracer_trail, top)
    out = FlowDrawing(quantity="speed", top=top, solid=False, line_width=1.6)
    out.time = fluid_cache.load_frame(shown)[0].time
    out.counts = {"lines": len(lines) // 2, "triangles": 0, "tracers": len(points)}
    if len(lines):
        out.lines = batch_for_shader(
            gpu.shader.from_builtin("POLYLINE_SMOOTH_COLOR"), "LINES",
            {"pos": lines.astype(np.float32), "color": line_colors.astype(np.float32)})
    if len(points):
        out.points = batch_for_shader(
            gpu.shader.from_builtin("POINT_FLAT_COLOR"), "POINTS",
            {"pos": points.astype(np.float32), "color": point_colors.astype(np.float32)})
    return out


def draw_points(batch, scale: float) -> None:
    shader = gpu.shader.from_builtin("POINT_FLAT_COLOR")
    gpu.state.point_size_set(_POINT_SIZE * scale)
    shader.bind()
    batch.draw(shader)
    gpu.state.point_size_set(1.0)


@bpy.app.handlers.persistent
def forget_tracers(*_args):
    """``load_post`` handler: the tracers of the file before."""
    fluid_traces.forget()


def register():
    bpy.app.handlers.load_post.append(forget_tracers)


def unregister():
    for old in [h for h in bpy.app.handlers.load_post
                if getattr(h, "__name__", "") == forget_tracers.__name__
                and getattr(h, "__module__", "") == forget_tracers.__module__]:
        bpy.app.handlers.load_post.remove(old)
    if bpy.app.timers.is_registered(_watch):
        bpy.app.timers.unregister(_watch)
    trace = fluid_traces.current()
    fluid_traces.forget()
    if trace is not None:
        trace.wait()        # its code is about to go
