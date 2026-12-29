# File: flow_view_panel.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Flow View panel: how the fetched air of the Fluid Simulator is drawn in
# the viewport. What it says of the drawing is what the overlay last built, so
# a redraw reads no file.

import textwrap

import bpy  # pyright: ignore

from bpy.types import Panel  # pyright: ignore

from ...core import fluid_cache
from ...core.utils import get_category_name, ui_scale
from ...i18n.text import iface_
from ...models.groups import get_addon_data, has_addon_data
from . import flow_picture, flow_tracers
from .overlay import flow_view_drawing
from .overlay_geometry import flow_view


def _say(layout, context, text: str, icon: str = "INFO") -> None:
    """*text* over as many lines as the sidebar's width needs."""
    letters = int(context.region.width / (7.5 * ui_scale(context))) - 6
    column = layout.column(align=True)
    for i, line in enumerate(textwrap.wrap(text, max(letters, 16))):
        column.label(text=line, icon="BLANK1" if i else icon)


def _draw_status(layout, context, state) -> None:
    """What is on screen, or why nothing is."""
    scene = context.scene
    if not fluid_cache.listing().frames:
        _say(layout, context, iface_("No air fetched yet."))
        _say(layout, context, iface_("Run a scene with a Fluid Simulator, then fetch."), "BLANK1")
        return
    if fluid_cache.shown_frame(flow_view.solver_frame(scene, state)) is None:
        _say(layout, context, iface_("No air at this frame. Move past the starting frame."))
        return
    drawing = flow_view_drawing()
    if state.flow_view_show and drawing is not None and drawing.error:
        _say(layout, context, iface_("The air cannot be read: {error}").format(error=drawing.error), "ERROR")
        return
    for note in (flow_view.held_note(scene, state), flow_tracers.note(state)):
        if note:
            _say(layout, context, note)


def _from_slice(state) -> bool:
    return state.flow_view_kind == "TRACERS" and state.flow_tracer_release == "SLICE"


def _draw_tracers(column, context, state) -> None:
    column.prop(state, "flow_tracer_release")
    if state.flow_tracer_release == "BOX":
        column.prop_search(state, "flow_tracer_object", context.scene, "objects")
    column.prop(state, "flow_tracer_steady")
    if not state.flow_tracer_steady:
        column.prop(state, "flow_tracer_frame")
    column.prop(state, "flow_tracer_count")
    column.prop(state, "flow_tracer_life")
    column.prop(state, "flow_tracer_trail")


# [feature] panel:FLOWVIEW_PT_FlowView
class FLOWVIEW_PT_FlowView(Panel):
    """How the simulated air is drawn"""

    bl_idname = "FLOWVIEW_PT_FlowView"
    bl_label = "Flow View"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = get_category_name()
    bl_parent_id = "FLUIDSIM_PT_FluidSimulator"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return has_addon_data(context.scene)

    def draw_header(self, context):
        self.layout.prop(get_addon_data(context.scene).state, "flow_view_show", text="")

    def draw(self, context):
        scene = context.scene
        state = get_addon_data(scene).state
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        _draw_status(layout, context, state)
        column = layout.column()
        column.enabled = state.flow_view_show
        column.prop(state, "flow_view_kind")
        kind = state.flow_view_kind
        if kind == "SLICE":
            column.prop(state, "flow_view_quantity")
        if kind == "TRACERS":
            _draw_tracers(column, context, state)
        if kind not in ("STREAMLINES", "TRACERS") or _from_slice(state):
            column.row().prop(state, "flow_view_axis", expand=True)
            column.prop(state, "flow_view_position", slider=True)
            drawing = flow_view_drawing()
            if kind != "TRACERS" and drawing is not None and drawing.planes:
                column.label(text=iface_("{axis} = {value} m").format(
                    axis=state.flow_view_axis, value=flow_view.number(drawing.planes[0])))
        if kind in ("STREAMLINES", "ARROWS"):
            column.prop(state, "flow_view_density")
        if kind == "SLICE":
            column.prop(state, "flow_view_opacity", slider=True)
        if kind != "CELLS":
            column.prop(state, "flow_view_auto_range")
            if not state.flow_view_auto_range:
                column.prop(state, "flow_view_top")
        if kind not in ("STREAMLINES", "TRACERS") or flow_picture.looks_at_slice(context):
            back = flow_picture.looks_at_slice(context)
            column.operator("flow.look_at_slice", icon="LOOP_BACK" if back else "VIEW_ORTHO",
                            text=iface_("Back to the View Before") if back else iface_("Look at Slice"))
        row = column.row(align=True)
        row.operator("flow.save_pictures", text=iface_("Save Picture"), icon="IMAGE_DATA").animation = False
        row.operator("flow.save_pictures", text=iface_("Save Animation"), icon="RENDER_ANIMATION").animation = True


def register():
    bpy.utils.register_class(FLOWVIEW_PT_FlowView)
    fluid_cache.register_handlers()
    flow_tracers.register()


def unregister():
    flow_tracers.unregister()
    fluid_cache.unregister_handlers()
    bpy.utils.unregister_class(FLOWVIEW_PT_FlowView)
