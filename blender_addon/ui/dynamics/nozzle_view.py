# File: nozzle_view.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The air nozzle in the viewport: the buttons that add and aim one, the two
# handles that drag its speed and its radius, and the drawing of the jet before
# any solve.

import math

import bpy  # pyright: ignore
import gpu  # pyright: ignore
from bpy.props import FloatProperty, FloatVectorProperty, IntProperty  # pyright: ignore
from bpy.types import Gizmo, GizmoGroup, Operator  # pyright: ignore
from bpy_extras import view3d_utils  # pyright: ignore
from gpu_extras.batch import batch_for_shader  # pyright: ignore
from mathutils import Matrix  # pyright: ignore
from mathutils.geometry import intersect_line_line  # pyright: ignore

from ...core.availability import refuse_when_unavailable
from ...core.selection import active_object
from ...core.utils import redraw_all_areas
from ...core.uuid_registry import object_index
from ...i18n.text import iface_
from ...models import fluid_sims as model
from ...models import nozzle
from ...models.enum_props import EnumProperty
from ...models.groups import get_addon_data, has_addon_data

# Scene units of arrow per m/s of speed.
ARROW = 0.02


def _active_sim(context):
    if not has_addon_data(context.scene):
        return None
    return model.active_sim(get_addon_data(context.scene).state)


# [node] fluid_emitter
# [feature] op:scene.fluid_nozzle_add
@refuse_when_unavailable
class SCENE_OT_FluidNozzleAdd(Operator):
    """Add a nozzle at the 3D cursor that blows air along its own Z axis"""

    bl_idname = "scene.fluid_nozzle_add"
    bl_label = "Add Air Nozzle"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:SCENE_OT_FluidNozzleAdd.shape
    shape: EnumProperty(
        name="Shape",
        items=[("ROUND", "Round", "A round opening"), ("SLOT", "Slot", "A flat, wide opening")],
        default="ROUND",
    )  # pyright: ignore

    @classmethod
    def poll(cls, context):
        obj = active_object(context)
        if obj is not None and obj.mode != "OBJECT":
            cls.poll_message_set(iface_("A nozzle is added in Object Mode"))
            return False
        return True

    def execute(self, context):
        sim = _active_sim(context)
        if sim is None:
            model.add_sim(get_addon_data(context.scene).state)
            sim = _active_sim(context)
        try:
            nozzle.add_nozzle(context, sim, shape=self.shape)
        except ValueError as why:
            self.report({"ERROR"}, str(why))
            return {"CANCELLED"}
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] none: a drag in the viewport; the node has the speed as an input
# [feature] op:scene.fluid_nozzle_drag
@refuse_when_unavailable
class SCENE_OT_FluidNozzleDrag(Operator):
    """Drag to set the nozzle's speed or radius. Ctrl snaps, Esc cancels"""

    bl_idname = "scene.fluid_nozzle_drag"
    bl_label = "Drag Nozzle"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    # [feature] prop:SCENE_OT_FluidNozzleDrag.what
    what: EnumProperty(
        items=[("SPEED", "Speed", "Set the speed"), ("RADIUS", "Radius", "Set the opening's size")],
        options={"SKIP_SAVE"},
    )  # pyright: ignore

    # [feature] prop:SCENE_OT_FluidNozzleDrag.value
    value: FloatProperty(
        name="Value", min=0.0, options={"SKIP_SAVE"},
        description="The speed in m/s, or the radius of the opening",
    )  # pyright: ignore
    # [feature] prop:SCENE_OT_FluidNozzleDrag.axis
    axis: IntProperty(
        name="Axis", min=0, max=1, options={"SKIP_SAVE"},
        description="The axis of the opening, X or Y, whose half width the radius is",
    )  # pyright: ignore

    @classmethod
    def poll(cls, context):
        return nozzle.active_nozzle(context) is not None

    def execute(self, context):
        _, emitter, obj = nozzle.active_nozzle(context)
        if self.what == "SPEED":
            emitter.speed = self.value
            note = self._tell_nodes(context, obj, f"{self.value:.2f} m/s")[1]
            if note:
                self.report({"WARNING"}, note)
        else:
            if self.value <= 0.0 or nozzle.half_width(obj, self.axis) <= 0.0:
                # [feature] msg:SCENE_OT_FluidNozzleDrag.the_sizes_of_a_nozzle_must
                self.report({"ERROR"}, iface_("The sizes of a nozzle must be above 0"))
                return {"CANCELLED"}
            nozzle.resize(context, obj, self.axis, self.value)
        redraw_all_areas(context)
        return {"FINISHED"}

    def _tell_nodes(self, context, obj, speed: str) -> tuple:
        """Write the speed to the nodes. Returns ``(before, note)``, where
        *note* says what Apply would do otherwise than the handle did."""
        from ...nodes import nozzle as nozzle_nodes

        before, holding, unread = nozzle_nodes.follow_speed(obj.name, _active_sim(context).name, self.value)
        if unread:
            return before, iface_("{speed}; the node graph '{graph}' was not updated: {why}").format(
                speed=speed, graph=unread[0], why=unread[1])
        if holding:
            return before, iface_("{speed}; the node '{node}' sets the speed again on Apply").format(
                speed=speed, node=holding)
        return before, ""

    def _along(self, context, event):
        """How far along the handle's axis the mouse points."""
        region, view = context.region, context.region_data
        at = (event.mouse_region_x, event.mouse_region_y)
        start = view3d_utils.region_2d_to_origin_3d(region, view, at)
        ray = view3d_utils.region_2d_to_vector_3d(region, view, at)
        found = intersect_line_line(start, start + ray, self.origin, self.origin + self.direction)
        return None if found is None else (found[1] - self.origin).dot(self.direction)

    def invoke(self, context, event):
        if context.region_data is None:
            return {"CANCELLED"}
        _, emitter, obj = nozzle.active_nozzle(context)
        self.target = obj.session_uid
        self.origin, x, z = nozzle.frame(obj)
        side = x if self.axis == 0 else z.cross(x)
        self.direction = z if self.what == "SPEED" else side
        self.speed, self.scale = emitter.speed, obj.scale.copy()
        self.radius = nozzle.half_width(obj, self.axis)
        self.value = self.speed if self.what == "SPEED" else self.radius
        self.start = self._along(context, event)
        # What the nodes held, which may not be the emitter's speed yet.
        self.node_speeds = {}
        if self.start is None:
            return {"CANCELLED"}
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        found = nozzle.active_nozzle(context)
        if found is None or found[2].session_uid != self.target:
            # Deleted or deselected under the drag (a tool's call): what it
            # wrote so far stays, as an undo step.
            self.cancel(context)
            return {"FINISHED"}
        _, emitter, obj = found
        if event.type in {"ESC", "RIGHTMOUSE"}:
            emitter.speed, obj.scale = self.speed, self.scale
            from ...nodes import nozzle as nozzle_nodes

            nozzle_nodes.restore_speed(self.node_speeds)
            self.cancel(context)
            redraw_all_areas(context)
            return {"CANCELLED"}
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self.cancel(context)
            return {"FINISHED"}
        if event.type == "MOUSEMOVE":
            along = self._along(context, event)
            if along is not None:
                moved = along - self.start
                if self.what == "SPEED":
                    value = max(0.0, self.speed + moved / ARROW)
                    self.value = round(value * 2.0) / 2.0 if event.ctrl else value
                    text = f"{self.value:.2f} m/s"
                    emitter.speed = self.value
                    before, note = self._tell_nodes(context, obj, text)
                    self.node_speeds = {**before, **self.node_speeds}
                    text = note or text
                else:
                    value = max(0.05 * self.radius, self.radius + moved)
                    if event.ctrl:
                        value = max(0.005, round(value / 0.005) * 0.005)
                    self.value = value
                    text = f"{value * 1000.0:.1f} mm"
                    nozzle.resize(context, obj, self.axis, self.value)
                redraw_all_areas(context)
                context.area.header_text_set(text)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        """Also Blender's own end of the drag, as when its window closes."""
        if context.area is not None:
            context.area.header_text_set(None)


# [node] none: a click in the viewport; the object's rotation is Blender's own
# [feature] op:scene.fluid_nozzle_aim
@refuse_when_unavailable
class SCENE_OT_FluidNozzleAim(Operator):
    """Click a surface to turn the active nozzle toward it. Esc cancels"""

    bl_idname = "scene.fluid_nozzle_aim"
    bl_label = "Aim at Point"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:SCENE_OT_FluidNozzleAim.point
    point: FloatVectorProperty(
        name="Point", size=3, subtype="XYZ", options={"SKIP_SAVE"},
        description="The place in the world the nozzle turns toward",
    )  # pyright: ignore

    @classmethod
    def poll(cls, context):
        if nozzle.active_nozzle(context) is None:
            cls.poll_message_set(iface_("Select a nozzle of the picked simulator"))
            return False
        return True

    def execute(self, context):
        obj = nozzle.active_nozzle(context)[2]
        try:
            nozzle.aim_at(context, obj, self.point)
        except ValueError as why:
            self.report({"ERROR"}, str(why))
            return {"CANCELLED"}
        redraw_all_areas(context)
        return {"FINISHED"}

    def invoke(self, context, event):
        self.target = nozzle.active_nozzle(context)[2].session_uid
        context.window_manager.modal_handler_add(self)
        context.workspace.status_text_set(iface_("Click a surface to aim at; Esc cancels"))
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        found = nozzle.active_nozzle(context)
        # A nozzle deleted or deselected while the click is awaited: left
        # running, this would swallow every click with nothing to aim.
        if (found is None or found[2].session_uid != self.target
                or event.type in {"ESC", "RIGHTMOUSE"}):
            self.cancel(context)
            return {"CANCELLED"}
        if event.type != "LEFTMOUSE" or event.value != "PRESS":
            return {"PASS_THROUGH"}
        hit = _surface_under(context, event)
        if hit is None:
            return {"RUNNING_MODAL"}
        self.point = hit
        self.cancel(context)
        return self.execute(context)

    def cancel(self, context):
        if context.workspace is not None:
            context.workspace.status_text_set(None)


def _surface_under(context, event):
    """The point of the surface under the mouse in any 3D viewport, or None."""
    for area in context.window.screen.areas:
        if area.type != "VIEW_3D":
            continue
        for region in area.regions:
            x, y = event.mouse_x - region.x, event.mouse_y - region.y
            if region.type != "WINDOW" or not (0 <= x < region.width and 0 <= y < region.height):
                continue
            view = area.spaces.active.region_3d
            start = view3d_utils.region_2d_to_origin_3d(region, view, (x, y))
            ray = view3d_utils.region_2d_to_vector_3d(region, view, (x, y))
            hit = context.scene.ray_cast(context.evaluated_depsgraph_get(), start, ray)
            return hit[1] if hit[0] else None
    return None


class VIEW3D_GGT_FluidNozzle(GizmoGroup):
    bl_idname = "VIEW3D_GGT_fluid_nozzle"
    bl_label = "Air Nozzle"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT", "SHOW_MODAL_ALL"}

    @classmethod
    def poll(cls, context):
        return nozzle.active_nozzle(context) is not None

    def setup(self, context):
        self.handles = {}
        for what, color in (("SPEED", (0.2, 0.8, 1.0)), ("RADIUS", (1.0, 0.75, 0.2))):
            handle: Gizmo = self.gizmos.new("GIZMO_GT_move_3d")
            drag = handle.target_set_operator("scene.fluid_nozzle_drag")
            drag.what = what
            if what == "RADIUS":
                self.radius_drag = drag
            handle.draw_options = {"FILL", "ALIGN_VIEW"}
            handle.color, handle.alpha = color, 0.9
            handle.color_highlight, handle.alpha_highlight = (1.0, 1.0, 1.0), 1.0
            handle.scale_basis = 0.18
            handle.use_draw_modal = True
            self.handles[what] = handle

    def draw_prepare(self, context):
        found = nozzle.active_nozzle(context)
        if found is None:
            return
        _, emitter, obj = found
        origin, x, z = nozzle.frame(obj)
        self.handles["SPEED"].matrix_basis = Matrix.Translation(origin + z * (emitter.speed * ARROW))
        view = context.region_data.view_matrix.to_3x3().inverted().col[2]
        axis = nozzle.side_axis(obj, view)
        self.radius_drag.axis = axis
        side = x if axis == 0 else z.cross(x)
        self.handles["RADIUS"].matrix_basis = Matrix.Translation(
            origin + side * nozzle.half_width(obj, axis))


def _jet_lines(scene):
    """``(color, segments)`` of each nozzle of the picked simulator."""
    if not has_addon_data(scene):
        return
    sim = model.active_sim(get_addon_data(scene).state)
    if sim is None:
        return
    for emitter in sim.emitters:
        obj = model.emitter_object(emitter)
        if emitter.aim != "OBJECT" or obj is None or not obj.visible_get():
            continue
        if model.emitter_problem(scene, emitter):
            color = (1.0, 0.25, 0.2, 0.9)
        elif model.emitter_is_idle(emitter):
            color = (0.6, 0.6, 0.6, 0.8)
        else:
            color = (0.2, 0.8, 1.0, 0.8)
        origin, x, z = nozzle.frame(obj)
        y = z.cross(x)
        radius = 0.5 * nozzle.opening_size(obj)
        length = emitter.speed * ARROW
        ring = [x * c + y * s for c, s in _CIRCLE]
        near = [origin + p * radius for p in ring]
        # The cone widens as a free jet roughly does, about 1 in 5.
        far = [origin + z * length + p * (radius + 0.2 * length) for p in ring]
        lines = []
        for i in range(len(ring)):
            j = (i + 1) % len(ring)
            lines += [near[i], near[j]]
            if length > 0.0:
                lines += [far[i], far[j]]
                if i % 6 == 0:
                    lines += [near[i], far[i]]
        if length > 0.0:
            tip = origin + z * length
            head = min(0.25 * length, radius)
            lines += [origin, tip]
            for side in (x, -x, y, -y):
                lines += [tip, tip - z * head + side * 0.4 * head]
        yield color, lines


_CIRCLE = [(math.cos(math.tau * i / 24), math.sin(math.tau * i / 24)) for i in range(24)]
_draw_handle = [None]


def _draw():
    context = bpy.context
    space = context.space_data
    if space is None or not space.overlay.show_overlays:
        return
    with object_index():
        jets = list(_jet_lines(context.scene))
    for color, lines in jets:
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        batch = batch_for_shader(shader, "LINES", {"pos": [tuple(p) for p in lines]})
        gpu.state.blend_set("ALPHA")
        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        shader.uniform_float("lineWidth", 2.0)
        shader.uniform_float("color", color)
        batch.draw(shader)
        gpu.state.blend_set("NONE")


_classes = (SCENE_OT_FluidNozzleAdd, SCENE_OT_FluidNozzleDrag, SCENE_OT_FluidNozzleAim,
            VIEW3D_GGT_FluidNozzle)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    _draw_handle[0] = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")


def unregister():
    if _draw_handle[0] is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle[0], "WINDOW")
        _draw_handle[0] = None
    from .utils import unregister_classes

    # Ends a running modal first: Blender frees one of an unregistered class
    # without calling its cancel().
    unregister_classes(_classes)
