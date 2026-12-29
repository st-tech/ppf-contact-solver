# File: fluid_sim_panel.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Fluid Simulator panel: the scene's simulators, the settings of the picked
# one, and the objects that blow air into it. A redraw stays cheap: what is
# shown is read from declarations, and the starting grid from its last answer.

import bpy  # pyright: ignore
from bpy.types import Panel, UIList  # pyright: ignore

from ...core.utils import get_category_name
from ...i18n.text import iface_, join
from ...models import fluid_sims as model
from ...models import nozzle
from ...models.groups import get_addon_data, has_addon_data
from .force_field_status import draw_wrapped
from .utils import unregister_classes


# [feature] list:SCENE_UL_FluidSims
class SCENE_UL_FluidSims(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_property, index=0):
        layout.prop(item, "name", text="", emboss=False, icon="OUTLINER_OB_FORCE_FIELD")


# [feature] list:SCENE_UL_FluidEmitters
class SCENE_UL_FluidEmitters(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_property, index=0):
        problem = model.emitter_problem(context.scene, item)
        layout.label(text=model.emitter_name(item), translate=False,
                     icon="ERROR" if problem else "OUTLINER_OB_MESH")


def _split_column(layout, **kwargs):
    column = layout.column(**kwargs)
    column.use_property_split = True
    column.use_property_decorate = False
    return column


def _draw_influence(layout, context, sim) -> None:
    """Which groups the air of *sim* pushes."""
    names = [g.name or iface_("Dynamics Group") for g in model.influenced_groups(context.scene, sim)]
    if names:
        draw_wrapped(layout, context, iface_("Influences: {groups}").format(groups=join(", ", names)),
                     icon="LINKED")
    else:
        draw_wrapped(layout, context, iface_(
            "No group is influenced yet. Pick this simulator in the Material Params of a "
            "dynamics group"), icon="INFO")


def _draw_emitters(layout, context, sim) -> None:
    box = layout.box()
    box.label(text=iface_("Emitters"), icon="PARTICLES")
    add = box.row(align=True)
    add.operator("scene.fluid_nozzle_add", text=iface_("Add Air Nozzle"),
                 icon="FORCE_WIND").shape = "ROUND"
    add.operator("scene.fluid_nozzle_add", text=iface_("Add Slot Nozzle")).shape = "SLOT"
    row = box.row()
    row.template_list("SCENE_UL_FluidEmitters", "", sim, "emitters", sim, "emitters_index", rows=2)
    side = row.column(align=True)
    side.operator("scene.fluid_emitter_add", text="", icon="ADD")
    side.operator("scene.fluid_emitter_remove", text="", icon="REMOVE")
    if not len(sim.emitters):
        draw_wrapped(box, context, iface_(
            "Select closed meshes and add them to blow air"), icon="INFO", depth=2)
        return
    if not 0 <= sim.emitters_index < len(sim.emitters):
        return
    item = sim.emitters[sim.emitters_index]
    problem = model.emitter_problem(context.scene, item)
    if problem:
        draw_wrapped(box, context, f"{model.emitter_name(item)}: {problem}", icon="ERROR", depth=2)
    column = _split_column(box)
    column.prop(item, "aim")
    if item.aim == "OBJECT":
        column.prop(item, "speed")
        column.operator("scene.fluid_nozzle_aim", icon="EYEDROPPER")
        _draw_opening(box, context, sim, item)
    else:
        column.prop(item, "velocity")
    column.prop(item, "use_frame_range")
    if item.use_frame_range:
        frames = column.column(align=True)
        frames.prop(item, "frame_start")
        frames.prop(item, "frame_end")
    if model.emitter_is_idle(item):
        why = (iface_("It does nothing yet: give it a speed, or let its object move")
               if item.aim == "OBJECT"
               else iface_("It does nothing yet: give it a velocity, or let its object move"))
        draw_wrapped(box, context, why, icon="INFO", depth=2)


def _draw_opening(layout, context, sim, item) -> None:
    """Say where the opening is too few cells wide for a clean jet."""
    obj = model.emitter_object(item)
    across = None if obj is None else nozzle.cells_across(sim, obj)
    if across is not None and across < nozzle.CELLS_ACROSS:
        draw_wrapped(layout, context, iface_(
            "The opening is {cells} cells wide, so the jet may come out in stripes. Widen it or "
            "lower Cell Size to have {least} or more").format(
                cells=f"{across:.1f}", least=nozzle.CELLS_ACROSS), icon="ERROR", depth=2)


def _expander(layout, state, prop: str) -> bool:
    """A closed part of a box, and whether it is open."""
    opened = getattr(state, prop)
    layout.prop(state, prop, icon="TRIA_DOWN" if opened else "TRIA_RIGHT", emboss=False)
    return opened


def _draw_grid_numbers(layout, context, sim, found) -> None:
    """What the starting grid takes, and what gives way when it does not fit."""
    from ...core.fluid_sim import describe_choice
    from .overlay_geometry.flow_view import memory_text

    if found.error:
        draw_wrapped(layout, context, found.error, icon="ERROR")
        return
    if found.choice is not None:
        draw_wrapped(layout, context, describe_choice(found.choice), icon="INFO")
    if found.grid is None:
        draw_wrapped(layout, context, iface_(
            "Nothing to build a grid around: let the simulator influence a group, or add an "
            "emitter"), icon="INFO")
        return
    grid = found.grid
    draw_wrapped(layout, context, iface_(
        "Starts with {cells} cells ({memory}), up to {most} at Max Cells").format(
            cells=f"{grid.cells:,}", memory=memory_text(grid.bytes),
            most=memory_text(grid.bytes_with(sim.max_cells))), icon="MESH_GRID")
    if not grid.fits:
        draw_wrapped(layout, context, iface_(
            "The objects do not fit in Max Cells at any cell size. Raise Max Cells"), icon="ERROR")
    elif grid.rough:
        draw_wrapped(layout, context, iface_(
            "Max Cells does not hold cells of {size} m around the objects. They would get cells of "
            "{larger} m").format(size=f"{grid.cell:.3g}", larger=f"{grid.cell * 2 ** grid.rough:.3g}"),
            icon="ERROR")
    elif found.choice is None and grid.cells > 0.5 * sim.max_cells:
        draw_wrapped(layout, context, iface_(
            "The objects take more than half of Max Cells, which leaves little for the moving air"),
            icon="ERROR")


def _draw_grid(layout, context, state, sim) -> None:
    from . import fluid_grid_preview

    box = layout.box()
    box.label(text=iface_("Grid"), icon="MESH_GRID")
    column = _split_column(box)
    column.prop(sim, "cell_from")
    from_triangles = sim.cell_from == "TRIANGLE"
    if from_triangles:
        column.prop(sim, "cells_per_edge")
        column.prop(sim, "smallest_cell")
        column.prop(sim, "object_share")
    else:
        column.prop(sim, "cell_size")
    column.prop(sim, "max_cells")
    column.prop(state, "fluid_grid_show")
    if state.fluid_grid_show:
        column.row().prop(state, "flow_view_axis", expand=True)
        column.prop(state, "flow_view_position", slider=True)
    if state.fluid_grid_show or from_triangles:
        _draw_grid_numbers(box, context, sim, fluid_grid_preview.preview(context, sim))
    if _expander(box, state, "show_fluid_grid_expert"):
        column = _split_column(box)
        column.prop(sim, "detail")
        column.prop(sim, "surface_cells")
        column.prop(sim, "levels")
        column.prop(sim, "rebuild_every")


def _draw_pressure(layout, state, sim) -> None:
    box = layout.box()
    if _expander(box, state, "show_fluid_pressure"):
        column = _split_column(box)
        column.prop(sim, "max_iterations")
        column.prop(sim, "residual")
        column.prop(sim, "residual_speed")
        column.prop(sim, "sweeps")
        column.prop(sim, "stop_unsolved")


def _draw_work(layout, context, state) -> None:
    """What the fetched frames took, one part for each simulator of the run."""
    from ...core import fluid_cache, fluid_frame
    from ...core.fluid_grid import BYTES_PER_CELL
    from .overlay_geometry.flow_view import memory_text

    try:
        scene = fluid_cache.load_scene()
        runs = {k: e for k, e in fluid_cache.extents().items() if e.work.blocks}
    except (OSError, fluid_cache.FluidCacheError, fluid_frame.FluidFrameError) as e:
        draw_wrapped(layout, context, str(e), icon="ERROR")
        return
    if scene is None or not runs:
        return
    box = layout.box()
    opened = _expander(box, state, "show_fluid_work")
    for index, run in sorted(runs.items()):
        work, name = run.work, scene.names[index]
        if work.cut_short:
            # A solve that was cut short took as many iterations as the run allowed,
            # which need not be what the panel says now.
            draw_wrapped(box, context, iface_(
                "{sim}: {count} pressure solves stopped at the limit of {limit} iterations, with a "
                "relative residual up to {residual}. Raise Max Iterations, or allow a larger Relative Residual").format(
                    sim=name, count=work.cut_short, limit=work.most_iterations, residual=f"{work.most_residual:.1e}"),
                icon="ERROR")
        if not opened:
            continue
        column = box.column(align=True)
        column.label(text=name, icon="MOD_FLUIDSIM", translate=False)
        cells = work.blocks * fluid_frame.CELLS
        for title, value in (
                (iface_("Iterations"), iface_("{last} in the last step, at most {most}").format(
                    last=work.last_iterations, most=work.most_iterations)),
                (iface_("Relative Residual"), iface_("{last} in the last step, at most {most}").format(
                    last=f"{work.last_residual:.1e}", most=f"{work.most_residual:.1e}")),
                (iface_("Cells"), f"{cells:,} ({memory_text(cells * BYTES_PER_CELL)})"),
                (iface_("Time per Step"), iface_("{ms} ms").format(ms=f"{1000 * work.seconds:.3g}"))):
            row = column.split(factor=0.4)
            row.label(text=title, translate=False)
            row.label(text=value, translate=False)
        for level, blocks in enumerate(run.by_level):
            if blocks:
                row = column.split(factor=0.4)
                row.label(text=iface_("Cells of {size} m").format(size=f"{run.cell * 2 ** level:.3g}"),
                          translate=False)
                row.label(text=f"{int(blocks) * fluid_frame.CELLS:,}", translate=False)
        still = work.blocks - int(run.by_level.sum())
        if still > 0:
            row = column.split(factor=0.4)
            row.label(text=iface_("Cells in still air"), translate=False)
            row.label(text=f"{still * fluid_frame.CELLS:,}", translate=False)


def draw_sim(layout, context, sim) -> None:
    """The settings of one simulator."""
    _draw_influence(layout, context, sim)
    state = get_addon_data(context.scene).state
    _draw_grid(layout, context, state, sim)

    air = layout.box()
    air.label(text=iface_("Air"), icon="FORCE_WIND")
    column = _split_column(air)
    column.prop(sim, "air_density")
    column.prop(sim, "wind")
    column.prop(sim, "vorticity")
    column.prop(sim, "two_way")

    _draw_emitters(layout, context, sim)
    _draw_pressure(layout, state, sim)


# [feature] panel:FLUIDSIM_PT_FluidSimulator
class FLUIDSIM_PT_FluidSimulator(Panel):
    """Air that pushes the simulated objects and is pushed by them"""

    bl_idname = "FLUIDSIM_PT_FluidSimulator"
    bl_label = "Fluid Simulator"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = get_category_name()
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return has_addon_data(context.scene)

    def draw(self, context):
        from ...nodes.editor import draw_graph_notice

        layout = self.layout
        draw_graph_notice(layout, context)
        state = get_addon_data(context.scene).state
        row = layout.row()
        row.template_list("SCENE_UL_FluidSims", "", state, "fluid_sims", state, "fluid_sims_index",
                          rows=2)
        side = row.column(align=True)
        side.operator("scene.fluid_sim_add", text="", icon="ADD")
        side.operator("scene.fluid_sim_remove", text="", icon="REMOVE")
        sim = model.active_sim(state)
        if sim is not None:
            draw_sim(layout, context, sim)
            _draw_work(layout, context, state)
        elif not len(state.fluid_sims):
            draw_wrapped(layout, context, iface_(
                "Add a simulator to fill the scene with air"), icon="INFO")


_classes = (SCENE_UL_FluidSims, SCENE_UL_FluidEmitters, FLUIDSIM_PT_FluidSimulator)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    unregister_classes(_classes)
