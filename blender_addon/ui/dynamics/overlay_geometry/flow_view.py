# File: flow_view.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Flow View overlay: the fetched air of the Fluid Simulator at the current
# frame, and its legend. `core/fluid_view.py` makes the arrays; this module
# reads the settings, puts the arrays on the graphics card and draws them.
#
# The air is built again when the frame shown, a setting, the air of that frame
# or what all fetched frames span together changes (`flow_view_key`), never on a
# zoom or an orbit, nor for each frame a fetch adds. The outlines of the
# objects a slice cuts are built apart (`flow_objects_key`), so an object that
# moves does not have the air read again.

from dataclasses import dataclass, field

import blf  # pyright: ignore
import bpy  # pyright: ignore
import gpu  # pyright: ignore
import numpy as np

from gpu_extras.batch import batch_for_shader  # pyright: ignore

from ....core import fluid_cache, fluid_cut, fluid_view
from ....core.fluid_frame import FluidFrameError
from ....i18n.text import iface_

_AXES = ("X", "Y", "Z")
_LINE_WIDTH = {"STREAMLINES": 1.8, "ARROWS": 2.2, "CELLS": 1.2}
_OUTLINE_WIDTH = 3.5


@dataclass
class FlowDrawing:
    """The batches of the Flow View and what its legend and panel say."""

    lines: object = None
    tris: object = None
    points: object = None
    # Whether the triangles hide what is behind them (arrow heads do, a
    # see-through slice does not).
    solid: bool = True
    line_width: float = 1.0
    quantity: str = ""
    top: float = 0.0
    # (cell edge, color, cells) of each size, the smallest first.
    sizes: list = field(default_factory=list)
    # Bytes the grid takes, where that is worked out.
    memory: int = 0
    # Holds the answer drawn, so that its id stays its own.
    source: object = None
    planes: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)
    # The slice's axis, or None for a view without one.
    axis: int | None = None
    # The air's time, seconds from the start.
    time: float = 0.0
    error: str = ""

    @property
    def drawn(self) -> bool:
        return any(b is not None for b in (self.lines, self.tris, self.points))


@dataclass
class FlowObjects:
    """What the slice cuts of the objects, drawn over the air."""

    outline: object = None
    solids: object = None
    # Of each simulator, by index, the insides of its solids.
    insides: dict = field(default_factory=dict)
    # The (lower, upper) corners of every object in the air, Blender's axes.
    box: tuple | None = None


_EMPTY = FlowDrawing()


def solver_frame(scene, state) -> int:
    """The solver frame the timeline is at, counted from the starting frame."""
    from ....core.encoder import resolve_start_frame

    return scene.frame_current - resolve_start_frame(state)


def settings_view(state) -> fluid_view.View:
    quantity = state.flow_view_quantity.lower() if state.flow_view_kind == "SLICE" else "speed"
    return fluid_view.View(
        kind=state.flow_view_kind, quantity=quantity,
        axis=_AXES.index(state.flow_view_axis), position=state.flow_view_position,
        density=state.flow_view_density, opacity=state.flow_view_opacity,
        top=None if state.flow_view_auto_range else state.flow_view_top)


def flow_view_key(scene, state):
    """What the drawing depends on, or None when nothing is drawn."""
    if not state.flow_view_show:
        return None
    shown = fluid_cache.shown_frame(solver_frame(scene, state))
    if shown is None:
        return None
    v = settings_view(state)
    # Arrows are left out inside a solid, so they follow the objects.
    objects = flow_objects_key(scene, state) if v.kind == "ARROWS" else None
    if v.kind == "TRACERS":
        from .. import flow_tracers

        return (fluid_cache.directory(), fluid_cache.generation(), shown, v.kind, v.top,
                flow_tracers.key(scene, state, shown))
    return (fluid_cache.directory(), _air_version(shown, v), shown, objects,
            v.kind, v.quantity, v.axis, v.position, v.density, v.opacity, v.top)


def _boxes(extents) -> tuple:
    """The box of each simulator's air over all fetched frames."""
    return tuple(sorted(
        (index, None if e.lower is None else (tuple(e.lower), tuple(e.upper)))
        for index, e in extents.items()))


def _air_version(shown: int, view) -> tuple:
    """What a drawing of frame *shown* reads of the fetched files: that frame,
    the boxes of the air and the value of the last color."""
    try:
        extents = fluid_cache.extents()
    except (OSError, FluidFrameError):
        # The build says why; asked again after any change of the files.
        return (fluid_cache.generation(),)
    top = view.top
    if top is None and view.quantity != "vorticity":
        top = fluid_view.automatic_top(view.quantity, (), [e.tops for e in extents.values()])
    return fluid_cache.frame_version(shown), _boxes(extents), top


def flow_objects_key(scene, state):
    """What the objects' outlines depend on, or None when none is drawn."""
    from ..overlay import object_update_epoch

    if not state.flow_view_show or state.flow_view_kind in ("STREAMLINES", "TRACERS"):
        return None
    shown = fluid_cache.shown_frame(solver_frame(scene, state))
    if shown is None:
        return None
    return (scene.session_uid, scene.frame_current, scene.frame_subframe,
            object_update_epoch(), state.overlay_version,
            fluid_cache.directory(), _air_version(shown, settings_view(state)),
            state.flow_view_axis, state.flow_view_position,
            # Picking a simulator, hiding an object or renaming a simulator
            # changes none of the counters above.
            tuple((sim, obj.session_uid, solid)
                  for sim, obj, solid in air_members(scene, state)))


def air_members(scene, state):
    """``(simulator name, object, solid)`` of every visible mesh object a
    simulator influences, as the scene picks them now."""
    from ....core.force_field import _evaluated_in_view_layer
    from ....core.uuid_registry import get_object_by_uuid, object_index
    from ....models.fluid_sims import influenced_groups

    with object_index():
        for sim in state.fluid_sims:
            for group in influenced_groups(scene, sim):
                for assigned in group.assigned_objects:
                    obj = get_object_by_uuid(assigned.uuid) if assigned.included else None
                    if obj is not None and obj.type == "MESH" and _evaluated_in_view_layer(obj):
                        yield sim.name, obj, group.object_type != "SHELL"


def objects_in_air(scene, state) -> dict:
    """The ``fluid_cut.Surface`` of every object of ``air_members``, by the
    index the frames name its simulator with, as it is at the current frame."""
    from ....core.fluid_sim import _mesh

    held = fluid_cache.load_scene()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    members = list(air_members(scene, state))
    out = {}
    for index, name in enumerate(held.names if held else ()):
        surfaces = out[index] = []
        for sim, obj, solid in members:
            if sim != name:
                continue
            points, triangles = _mesh(obj, depsgraph)
            if not len(triangles):
                continue
            world = np.array(obj.evaluated_get(depsgraph).matrix_world)
            surfaces.append(fluid_cut.Surface(
                points=points @ world[:3, :3].T + world[:3, 3],
                triangles=triangles, solid=solid))
    return out


def surfaces_box(surfaces) -> tuple | None:
    """The (lower, upper) corners of *surfaces* (``objects_in_air``), or None
    where there is none. Without a GPU, which a background Blender lacks."""
    corners = [f(s.points, axis=0) for row in surfaces.values() for s in row
               for f in (np.min, np.max)]
    if not corners:
        return None
    return np.min(corners, axis=0), np.max(corners, axis=0)


def build_flow_objects(scene, state) -> FlowObjects:
    out, view = FlowObjects(), settings_view(state)
    lines, solids = [], []
    surfaces, extents = objects_in_air(scene, state), fluid_cache.extents()
    out.box = surfaces_box(surfaces)
    for index, row in surfaces.items():
        e = extents.get(index)
        if e is None or e.lower is None:
            continue
        cut = fluid_view.cut_objects(row, (e.lower, e.upper), view)
        out.insides[index] = cut.solids
        lines.append(cut.lines.reshape(-1, 3))
        solids += [fluid_cut.fill(s, view.axis) for s in cut.solids]
    for name, parts, kind, color in (
            ("outline", lines, "LINES", fluid_view.OUTLINE_COLOR),
            ("solids", solids, "TRIS", fluid_view.SOLID_COLOR)):
        points = np.concatenate([np.zeros((0, 3)), *parts])
        if len(points):
            shader = "POLYLINE_SMOOTH_COLOR" if kind == "LINES" else "SMOOTH_COLOR"
            setattr(out, name, batch_for_shader(
                gpu.shader.from_builtin(shader), kind,
                {"pos": points.astype(np.float32),
                 "color": np.tile(np.float32(color), (len(points), 1))}))
    return out


def flow_arrays(scene, state, insides=None):
    """``(drawings, view, top)`` for the current frame, without a GPU: one
    ``fluid_view.Drawing`` for each simulator. *insides* holds the insides of
    the solids in each one's air. Raises where a file cannot be read."""
    shown = fluid_cache.shown_frame(solver_frame(scene, state))
    frames = fluid_cache.load_frame(shown)
    extents = fluid_cache.extents()
    view = settings_view(state)
    top = view.top
    if top is None:
        top = fluid_view.automatic_top(
            view.quantity, frames, [e.tops for e in extents.values()])
    drawings = []
    for f in frames:
        e = extents[f.sim_index]
        box = None if e.lower is None else (e.lower, e.upper)
        solids = (insides or {}).get(f.sim_index, ())
        drawings.append(fluid_view.draw(f, box, view, top, solids))
    return drawings, view, top


def build_flow_view(scene, state, objects=None) -> FlowDrawing:
    try:
        if state.flow_view_kind == "TRACERS":
            from .. import flow_tracers

            return flow_tracers.build(scene, state, fluid_cache.shown_frame(solver_frame(scene, state)))
        drawings, view, top = flow_arrays(
            scene, state, objects.insides if objects is not None else None)
    except (OSError, FluidFrameError) as e:
        return FlowDrawing(error=str(e))

    out = FlowDrawing(quantity=view.quantity, top=top, solid=view.kind != "SLICE",
                      line_width=_LINE_WIDTH.get(view.kind, 1.0))
    lines = np.concatenate([d.lines for d in drawings])
    tris = np.concatenate([d.tris for d in drawings])
    # Every kind but SLICE hands its corners in order.
    index, first = [], 0
    for d in drawings:
        if d.tri_index is not None:
            index.append(d.tri_index + first)
        first += len(d.tris)
    index = np.concatenate(index).astype(np.int32) if index else None
    out.counts = {"lines": len(lines) // 2,
                  "triangles": len(tris) // 3 if index is None else len(index)}
    if len(lines):
        out.lines = batch_for_shader(
            gpu.shader.from_builtin("POLYLINE_SMOOTH_COLOR"), "LINES",
            {"pos": lines.astype(np.float32),
             "color": np.concatenate([d.line_colors for d in drawings]).astype(np.float32)})
    if len(tris):
        out.tris = batch_for_shader(
            gpu.shader.from_builtin("SMOOTH_COLOR"), "TRIS",
            {"pos": tris.astype(np.float32),
             "color": np.concatenate([d.tri_colors for d in drawings]).astype(np.float32)},
            indices=index)
    out.axis = None if view.kind == "STREAMLINES" else view.axis
    out.time = fluid_cache.load_frame(fluid_cache.shown_frame(solver_frame(scene, state)))[0].time
    out.planes = [d.plane for d in drawings if d.plane is not None]
    sizes: dict = {}
    for size, rgb, cells in (s for d in drawings for s in d.sizes):
        sizes[size, rgb] = sizes.get((size, rgb), 0) + cells
    out.sizes = [(size, rgb, cells) for (size, rgb), cells in sorted(sizes.items())]
    return out


def build_fluid_grid(found, state) -> FlowDrawing:
    """The batches of Show Grid for a ``fluid_grid_preview.Preview``."""
    drawing = fluid_view.draw_grid(found.grid, found.box, _AXES.index(state.flow_view_axis),
                                   state.flow_view_position)
    out = FlowDrawing(line_width=_LINE_WIDTH["CELLS"], sizes=drawing.sizes, source=found,
                      planes=[drawing.plane], memory=found.grid.bytes,
                      axis=_AXES.index(state.flow_view_axis))
    out.counts = {"lines": len(drawing.lines) // 2, "triangles": 0}
    if len(drawing.lines):
        out.lines = batch_for_shader(
            gpu.shader.from_builtin("POLYLINE_SMOOTH_COLOR"), "LINES",
            {"pos": drawing.lines.astype("float32"), "color": drawing.line_colors.astype("float32")})
    return out


def _straight_on(axis: int) -> bool:
    """Whether the view being drawn looks at a slice across Blender's *axis*
    squarely, without perspective."""
    if gpu.matrix.get_projection_matrix()[3][3] != 1.0:
        return False
    along = gpu.matrix.get_model_view_matrix().to_3x3().normalized()[2]
    return abs(along[axis]) > 1.0 - 1e-6


def draw_flow_view(drawing: FlowDrawing, objects: FlowObjects | None, scale: float) -> None:
    """Draw the batches with the matrices in use (POST_VIEW handler). *scale* is
    the size of a line as thick as Blender draws its own.

    Looked at straight on, a slice lies over what is in front of it, as if that
    was cut away."""
    if not drawing.drawn:
        return
    size = gpu.state.viewport_get()[2:]
    over = drawing.axis is not None and _straight_on(drawing.axis)

    def lines(batch, width):
        shader = gpu.shader.from_builtin("POLYLINE_SMOOTH_COLOR")
        shader.bind()
        shader.uniform_float("viewportSize", size)
        shader.uniform_float("lineWidth", width * scale)
        batch.draw(shader)

    def triangles(batch):
        shader = gpu.shader.from_builtin("SMOOTH_COLOR")
        shader.bind()
        batch.draw(shader)

    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("ALWAYS" if over else "LESS_EQUAL")
    gpu.state.depth_mask_set(drawing.solid)
    if drawing.tris is not None:
        triangles(drawing.tris)
    gpu.state.depth_mask_set(False)
    if drawing.lines is not None:
        lines(drawing.lines, drawing.line_width)
    if drawing.points is not None:
        from ..flow_tracers import draw_points

        draw_points(drawing.points, scale)
    if objects is not None:
        if objects.solids is not None:
            triangles(objects.solids)
        if objects.outline is not None:
            # It lies in the objects' own surfaces, which would hide half of it.
            gpu.state.depth_test_set("ALWAYS")
            lines(objects.outline, _OUTLINE_WIDTH)
            gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(True)
    gpu.state.blend_set("NONE")


def number(value: float) -> str:
    return f"{value:.3g}"


def quantity_title(quantity: str) -> str:
    title = {
        "speed": iface_("Air Speed"),
        "pressure": iface_("Pressure"),
        "vorticity": iface_("Vorticity"),
    }[quantity]
    return f"{title} ({fluid_view.UNITS[quantity]})"


def held_note(scene, state) -> str:
    """Said while the frame drawn is an earlier one than the timeline's."""
    wanted = solver_frame(scene, state)
    shown = fluid_cache.shown_frame(wanted)
    if shown is None or shown == wanted:
        return ""
    offset = scene.frame_current - wanted
    return iface_("Frame {frame} is not fetched. Showing frame {shown}.").format(
        frame=scene.frame_current, shown=shown + offset)


def _screen_left() -> float:
    """The left end of the region, clear of the toolbar where it lies over it."""
    tools = next((r for r in bpy.context.area.regions if r.type == "TOOLS"), None)
    return tools.width if tools is not None and tools.width > 1 else 0


class _Legend:
    """Quads and words at the bottom, from *left* (pixels) on."""

    def __init__(self, left: float, scale: float):
        self.scale = scale
        self.left = left + 24 * scale
        self.points, self.colors, self.corners = [], [], []

    def __enter__(self):
        blf.enable(0, blf.SHADOW)
        blf.shadow(0, 3, 0.0, 0.0, 0.0, 0.9)
        blf.shadow_offset(0, 1, -1)
        blf.color(0, 1.0, 1.0, 1.0, 1.0)
        gpu.state.blend_set("ALPHA")
        return self

    def __exit__(self, *_):
        blf.disable(0, blf.SHADOW)
        gpu.state.blend_set("NONE")

    def quad(self, x0, x1, y0, y1, c0, c1=None):
        c1, k = c1 or c0, len(self.points)
        self.points.extend(((x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)))
        self.colors.extend(((*c0, 1.0), (*c1, 1.0), (*c1, 1.0), (*c0, 1.0)))
        self.corners.extend(((k, k + 1, k + 2), (k, k + 2, k + 3)))

    def back(self, x0, x1, y0, y1):
        """A dark pane behind the legend."""
        pad = 14 * self.scale
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        pane = batch_for_shader(
            shader, "TRIS", {"pos": ((x0 - pad, y0), (x1 + pad, y0), (x1 + pad, y1), (x0 - pad, y1))},
            indices=((0, 1, 2), (0, 2, 3)))
        shader.bind()
        shader.uniform_float("color", (0.09, 0.095, 0.11, 0.85))
        pane.draw(shader)

    def draw_quads(self):
        shader = gpu.shader.from_builtin("SMOOTH_COLOR")
        batch_for_shader(shader, "TRIS", {"pos": self.points, "color": self.colors},
                         indices=self.corners).draw(shader)

    def text(self, x, y, words, size=11.0, align=0.0):
        """*words* with their left end at *x*, or their middle or right end for
        an *align* of 0.5 or 1."""
        blf.size(0, size * self.scale)
        if align:
            x -= align * blf.dimensions(0, words)[0]
        blf.position(0, x, y, 0)
        blf.draw(0, words)


_DARK = (0.05, 0.05, 0.05)


def memory_text(size: float) -> str:
    """*size* bytes, rounded for reading."""
    return f"{size / 2**30:.1f} GB" if size >= 2**30 else f"{size / 2**20:.0f} MB"


def _rows_top(drawing, scale) -> float:
    """The height of the title above ``_size_rows``."""
    return (46 + 17 * (len(drawing.sizes) + 1.2) + 4) * scale


def _size_rows(legend, drawing, title, left) -> None:
    """One row a cell size with its number of cells, the largest at the top,
    and what they add up to."""
    scale = legend.scale
    side, step, bottom = 12 * scale, 17 * scale, 46 * scale
    total = iface_("{cells} cells").format(cells=f"{sum(s[2] for s in drawing.sizes):,}")
    if drawing.memory:
        total = f"{total}, {memory_text(drawing.memory)}"
    legend.text(left, bottom, total)
    rows = [(bottom + step * (i + 1.2), *row) for i, row in enumerate(drawing.sizes)]
    for y, _size, rgb, _cells in rows:
        legend.quad(left - 1, left + side + 1, y - 1, y + side + 1, _DARK)
        legend.quad(left, left + side, y, y + side, rgb)
    legend.draw_quads()
    for y, size, _rgb, cells in rows:
        legend.text(left + side + 8 * scale, y + 1.5 * scale, f"{number(size)} m")
        legend.text(left + 200 * scale, y + 1.5 * scale, f"{cells:,}", align=1.0)
    legend.text(left, _rows_top(drawing, scale), title, 12.0)


def draw_grid_legend(drawing: FlowDrawing, beside: bool) -> None:
    """The cells of Show Grid by size (POST_PIXEL handler), to the right of the
    Flow View's legend when that is there too."""
    if drawing.lines is None:
        return
    scale = bpy.context.preferences.system.ui_scale
    with _Legend(_screen_left(), scale) as legend:
        left = legend.left + (260 * scale if beside else 0)
        if bpy.context.region.width >= left + 220 * scale:
            legend.back(left, left + 220 * scale, 20 * scale, _rows_top(drawing, scale) + 19 * scale)
            _size_rows(legend, drawing, iface_("Starting Grid"), left)


def draw_flow_legend(drawing: FlowDrawing, scene, state) -> None:
    """The legend at the lower left of the 3D view (POST_PIXEL handler)."""
    from ..flow_tracers import note as tracers_note

    draw_legend(drawing, scene, state, _screen_left(), bpy.context.region.width,
                bpy.context.preferences.system.ui_scale, tracers_note(state))


def draw_legend(drawing: FlowDrawing, scene, state, left: float, right: float,
                scale: float, progress: str = "") -> None:
    """What the colors mean and the time of the air, between *left* and *right*
    (pixels) at the bottom. *progress* is said on screen, not in a picture."""
    if not drawing.drawn:
        return
    with _Legend(left, scale) as legend:
        left = legend.left
        width, height, bottom = 220 * scale, 12 * scale, 46 * scale
        if right < left + width:
            return
        note = held_note(scene, state) or progress
        top = _rows_top(drawing, scale) if drawing.sizes else bottom + height + 7 * scale
        # A slice can fill the view with any color of the ramp.
        legend.back(left, left + width, bottom - 26 * scale, top + (37 if note else 19) * scale)
        if drawing.sizes:
            _size_rows(legend, drawing, iface_("Cells"), left)
        else:
            ramp = fluid_view.RAMPS[drawing.quantity]
            legend.quad(left - 1, left + width + 1, bottom - 1, bottom + height + 1, _DARK)
            part = width / (len(ramp) - 1)
            for i in range(len(ramp) - 1):
                legend.quad(left + part * i, left + part * (i + 1), bottom, bottom + height,
                            ramp[i], ramp[i + 1])
            legend.draw_quads()
            low = -drawing.top if drawing.quantity == "pressure" else 0.0
            for t in (0.0, 0.5, 1.0):
                legend.text(left + t * width, bottom - 16 * scale,
                            number(low + t * (drawing.top - low)), align=0.5)
            legend.text(left, top, quantity_title(drawing.quantity), 12.0)
        legend.text(left + width, top, f"t = {drawing.time:.2f} s", 12.0, align=1.0)
        if note:
            legend.text(left, top + 18 * scale, note)
