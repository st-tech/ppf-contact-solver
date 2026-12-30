# File: flow_picture.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Getting the Flow View out of the viewport: the view straight onto its slice,
# and pictures or a movie of it.
#
# Blender's own viewport render does not call an add-on's drawing (measured in
# 5.2), so Save Pictures draws the 3D view into a buffer of the output's size
# and the flow over it. What it writes, and where, is what the Output
# properties say, as for Blender's own renders.

import os
import shutil
import struct
import tempfile
import time
import zlib

import bpy  # pyright: ignore
import gpu  # pyright: ignore
import numpy as np

from bpy.types import Operator  # pyright: ignore
from mathutils import Matrix, Quaternion, Vector  # pyright: ignore

from ...core import fluid_cache
from ...core.availability import refuse_when_unavailable
from ...core.op_reports import told
from ...core.replace_file import replacing
from ...core.stepped_op import SteppedOperator
from ...i18n.text import iface_
from ...models.groups import get_addon_data, has_addon_data
from . import flow_tracers, overlay
from .overlay_geometry import flow_view

# Rotation of the view that looks along each axis: from the right, from the
# front and from above, as Blender's own Right, Front and Top views.
_FACING = {
    "X": Quaternion((0.5, 0.5, 0.5, 0.5)),
    "Y": Quaternion((0.5 ** 0.5, 0.5 ** 0.5, 0.0, 0.0)),
    "Z": Quaternion((1.0, 0.0, 0.0, 0.0)),
}
# How much of the view the objects take up. The rest is the air around them.
_FILLED = 0.4

# What each 3D view showed before Look at Slice, by the view's address: its
# rotation, center, distance and perspective.
_before: dict = {}


def _state(context):
    return get_addon_data(context.scene).state


def _view_area(context):
    """The 3D view meant: the one the button is in, or for a script and an MCP
    tool the first of the window. None without one."""
    if context.area is not None and context.area.type == "VIEW_3D":
        return context.area
    windows = context.window_manager.windows
    window = context.window or (windows[0] if len(windows) else None)
    return next((a for a in window.screen.areas if a.type == "VIEW_3D"), None) if window else None


def _window_region(area):
    return next(r for r in area.regions if r.type == "WINDOW")


def _view_refusal(context) -> str:
    """Why there is no flow in a 3D view to look at, or ""."""
    # A background Blender holds the factory screen's 3D view but draws none:
    # turning it crashes Blender on Windows.
    if bpy.app.background or _view_area(context) is None:
        return iface_("No 3D view is open")
    if not has_addon_data(context.scene):
        return iface_("There is no air to show")
    state = _state(context)
    if not state.flow_view_show:
        return iface_("Turn on Show Flow first")
    if fluid_cache.shown_frame(flow_view.solver_frame(context.scene, state)) is None:
        return iface_("No air at this frame. Move past the starting frame.")
    return ""


def look_refusal(context) -> str:
    """Why the 3D view cannot be turned onto a slice, or ""."""
    refusal = _view_refusal(context)
    if not refusal and _state(context).flow_view_kind in ("STREAMLINES", "TRACERS"):
        refusal = iface_("Streamlines and tracers have no slice")
    # The slice's place is taken in the box of the moving air.
    if not refusal and all(e.lower is None for e in fluid_cache.extents().values()):
        refusal = iface_("The fetched air is still, so there is no slice to look at")
    return refusal


def looks_at_slice(context) -> bool:
    """Whether the 3D view shows a slice and can go back."""
    area = _view_area(context)
    return area is not None and area.spaces.active.as_pointer() in _before


# [node] action.look_at_flow_slice
# [feature] op:flow.look_at_slice
@refuse_when_unavailable
class FLOW_OT_LookAtSlice(Operator):
    """Look straight at the slice, with the objects in the middle: from above for Z, from the front for Y, from the right for X. Press again to go back to the view before"""

    bl_idname = "flow.look_at_slice"
    bl_label = "Look at Slice"

    @classmethod
    def poll(cls, context):
        if looks_at_slice(context):
            return True
        refusal = look_refusal(context)
        if refusal:
            cls.poll_message_set(refusal)
        return not refusal

    def execute(self, context):
        area = _view_area(context)
        view, key = area.spaces.active.region_3d, area.spaces.active.as_pointer()
        if key in _before:
            (view.view_rotation, view.view_location, view.view_distance,
             view.view_perspective) = _before.pop(key)
            return {"FINISHED"}
        low, high, plane = _framed(context)
        state = _state(context)
        _before[key] = (view.view_rotation.copy(), view.view_location.copy(),
                        view.view_distance, view.view_perspective)
        axis = "XYZ".index(state.flow_view_axis)
        center = (low + high) / 2
        center[axis] = plane
        view.view_perspective = "ORTHO"
        view.view_rotation = _FACING[state.flow_view_axis]
        view.view_location = center
        view.view_distance = 1.0
        view.update()
        # What is seen grows with the distance.
        turned = view.view_matrix.to_3x3() @ Vector(high - low)
        share = max(abs(turned[k]) * abs(view.window_matrix[k][k]) / 2 for k in (0, 1))
        view.view_distance = max(share, 1e-6) / _FILLED
        view.update()
        return {"FINISHED"}


def _framed(context):
    """The corners of what the view is to frame, and the slice's place: the
    objects in the air, or all of the air where there is none."""
    state = _state(context)
    box = flow_view.surfaces_box(flow_view.objects_in_air(context.scene, state))
    drawing = flow_view.settings_view(state)
    # Never empty: the button's poll refuses air that is still everywhere.
    extents = [e for e in fluid_cache.extents().values() if e.lower is not None]
    from ...core.fluid_frame import solver_to_blender_axes
    from ...core.fluid_view import solver_plane

    ends = solver_to_blender_axes(np.array([[e.lower, e.upper] for e in extents]))
    if box is None:
        ends = ends.reshape(-1, 3)
        box = ends.min(axis=0), ends.max(axis=0)
    plane = solver_plane(extents[0].lower, extents[0].upper, drawing.axis, drawing.position)[2]
    return np.array(box[0], dtype=float), np.array(box[1], dtype=float), plane


# ---------------------------------------------------------------------------
# Pictures
# ---------------------------------------------------------------------------


def _matrices(context, view, region, width: int, height: int):
    """``(view, projection)`` for a picture that shows all the 3D view shows."""
    if view.view_perspective == "CAMERA" and context.scene.camera is not None:
        depsgraph = context.evaluated_depsgraph_get()
        camera = context.scene.camera.evaluated_get(depsgraph)
        render = context.scene.render
        return camera.matrix_world.normalized().inverted(), camera.calc_matrix_camera(
            depsgraph, x=width, y=height,
            scale_x=render.pixel_aspect_x, scale_y=render.pixel_aspect_y)
    projection = view.window_matrix.copy()
    wider = (width / height) / (region.width / region.height)
    if wider > 1.0:
        projection[0] = projection[0] / wider
    else:
        projection[1] = projection[1] * wider
    return view.view_matrix.copy(), projection


def _picture(context, space, region, buffer, width: int, height: int) -> np.ndarray:
    """The 3D view and the flow at the current frame: ``(height, width, 3)``,
    the top row first."""
    scene, state = context.scene, _state(context)
    view, projection = _matrices(context, space.region_3d, region, width, height)
    # The legend and the lines keep their size against the picture.
    scale = min(width, height * 16 / 9) / 1100
    with buffer.bind():
        gpu.state.active_framebuffer_get().clear(color=(0.0, 0.0, 0.0, 1.0), depth=1.0)
        buffer.draw_view3d(scene, context.view_layer, space, region, view, projection,
                           do_color_management=True, draw_background=True)
        with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
            gpu.matrix.load_matrix(view)
            gpu.matrix.load_projection_matrix(projection)
            overlay.draw_flow(scene, state, scale)
            gpu.state.depth_test_set("NONE")
            gpu.matrix.load_matrix(Matrix.Identity(4))
            gpu.matrix.load_projection_matrix(Matrix((
                (2 / width, 0, 0, -1), (0, 2 / height, 0, -1), (0, 0, -1, 0), (0, 0, 0, 1))))
            drawing = overlay.flow_view_drawing()
            if drawing is not None:
                flow_view.draw_legend(drawing, scene, state, 0, width, scale)
        pixels = gpu.state.active_framebuffer_get().read_color(
            0, 0, width, height, 4, 0, "UBYTE")
    pixels.dimensions = width * height * 4
    return np.array(pixels, dtype=np.uint8).reshape(height, width, 4)[::-1, :, :3]


def _write_png(path: str, pixels: np.ndarray) -> None:
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))

    height, width = pixels.shape[:2]
    rows = np.zeros((height, 1 + 3 * width), dtype=np.uint8)
    rows[:, 1:] = pixels.reshape(height, -1)
    with open(path, "wb") as file:
        file.write(b"\x89PNG\r\n\x1a\n" + chunk(
            b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows.tobytes(), 1)) + chunk(b"IEND", b""))


def _copy_settings(source, target) -> None:
    for prop in source.bl_rna.properties:
        if prop.is_readonly or prop.type == "POINTER":
            continue
        value = getattr(source, prop.identifier)
        # Blender reads a choice the picked format does not offer as "".
        if prop.type != "ENUM" or value:
            setattr(target, prop.identifier, value)


def _write_output(scene, files: list, first: int, filepath: str) -> str:
    """Write the pictures *files*, one a frame from *first* on, to *filepath* in
    the format of *scene*'s Output properties, by Blender's own writer. The
    path written, a movie's or the picture's."""
    made_in = os.path.join(os.path.dirname(files[0]), "out", "")
    made = bpy.data.scenes.new("Flow Pictures")
    try:
        render, wanted = made.render, scene.render
        # The kind of file comes first: it decides what the others may be.
        render.image_settings.media_type = wanted.image_settings.media_type
        render.image_settings.file_format = wanted.image_settings.file_format
        _copy_settings(wanted.image_settings, render.image_settings)
        _copy_settings(wanted.ffmpeg, render.ffmpeg)
        render.resolution_x, render.resolution_y = _size(scene)
        render.resolution_percentage = 100
        render.fps, render.fps_base = wanted.fps, wanted.fps_base
        render.use_file_extension = wanted.use_file_extension
        render.filepath = filepath
        # The pictures hold the colors as they were on screen.
        made.display_settings.display_device = "sRGB"
        made.view_settings.view_transform = "Standard"
        made.sequencer_colorspace_settings.name = "sRGB"
        made.frame_start, made.frame_end = first, first + len(files) - 1
        strip = made.sequence_editor_create().strips.new_image(
            "Flow", files[0], channel=1, frame_start=first, fit_method="ORIGINAL")
        for path in files[1:]:
            strip.elements.append(os.path.basename(path))
        written = bpy.path.abspath(render.frame_path(frame=first))
        # Written beside the pictures, then moved, so that a writer that fails
        # leaves the user's file as it was.
        render.filepath = made_in + os.path.basename(filepath)
        bpy.ops.render.render(animation=True, scene=made.name)
        os.makedirs(os.path.dirname(written), exist_ok=True)
        with replacing(written) as path:
            shutil.move(render.frame_path(frame=first), path)
        return written
    finally:
        bpy.data.scenes.remove(made)


def _size(scene):
    render = scene.render
    # Movies of odd sizes are refused by most encoders.
    return tuple(max(2, int(n * render.resolution_percentage / 100) // 2 * 2)
                 for n in (render.resolution_x, render.resolution_y))


# [node] action.save_flow_pictures
# [feature] op:flow.save_pictures
@refuse_when_unavailable
class FLOW_OT_SavePictures(SteppedOperator, Operator):
    """Save this 3D view with the flow, its legend and time. The size, folder, frame range and file format, pictures or a movie, are those of the Output properties"""

    bl_idname = "flow.save_pictures"
    bl_label = "Save Flow Pictures"

    # [feature] prop:FLOW_OT_SavePictures.animation
    animation: bpy.props.BoolProperty(
        name="Animation",
        description="Save every frame of the frame range. Off saves the current frame",
        default=True,
        options={"SKIP_SAVE"},
    )  # pyright: ignore
    # [feature] prop:FLOW_OT_SavePictures.filepath
    filepath: bpy.props.StringProperty(
        name="File Path",
        description="Where to save, in place of the Output properties' path. The frame number and "
                    "file extension are added as for a render",
        default="",
        subtype="FILE_PATH",
        options={"SKIP_SAVE"},
    )  # pyright: ignore

    @classmethod
    def poll(cls, context):
        from .static_deform_ops import poll_timeline_idle

        refusal = _view_refusal(context)
        if not refusal and bpy.app.background:
            refusal = iface_("Pictures need a window; Blender runs in the background")
        if refusal:
            cls.poll_message_set(refusal)
            return False
        return poll_timeline_idle(cls)

    def steps(self, context, job):
        from ...core.encoder.steps import restore_frame

        scene, area = context.scene, _view_area(context)
        space, region = area.spaces.active, _window_region(area)
        width, height = _size(scene)
        start = scene.frame_current, scene.frame_subframe
        frames = (range(scene.frame_start, scene.frame_end + 1, scene.frame_step)
                  if self.animation else (scene.frame_current,))
        movie = self.animation and scene.render.is_movie_format
        if not self.animation and scene.render.is_movie_format:
            # [feature] msg:FLOW_OT_SavePictures.the_output_properties_are_set_to
            told(self).report({"ERROR"}, iface_(
                "The Output properties are set to a movie. Save an animation, or choose an image format"))
            return {"CANCELLED"}
        target = self.filepath or scene.render.filepath
        folder = tempfile.mkdtemp(prefix="flow-", dir=bpy.app.tempdir)
        buffer = gpu.types.GPUOffScreen(width, height)
        files, written = [], ""
        try:
            for i, frame in enumerate(frames):
                if self.animation:
                    scene.frame_set(frame)
                while not flow_tracers.ready(scene, _state(context)):
                    time.sleep(0.02)        # they are followed on another thread
                    yield
                path = os.path.join(folder, f"{i:06d}.png")
                _write_png(path, _picture(context, space, region, buffer, width, height))
                if movie:
                    files.append(path)
                else:
                    output = _write_output(scene, [path], frame, target)
                    written = written or output
                    os.remove(path)
                job.progress = (i + 1) / len(frames)
                yield
            if movie:
                written = _write_output(scene, files, scene.frame_start, target)
        except flow_tracers.TracerError as e:
            told(self).report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            buffer.free()
            shutil.rmtree(folder, ignore_errors=True)
            if self.animation and not job.stale:
                restore_frame(scene, *start)
        # [feature] msg:FLOW_OT_SavePictures.saved_frames_of_the_flow_to
        told(self).report({"INFO"}, iface_("Saved {count} frames of the flow to {path}").format(
            count=len(frames), path=written))
        return {"FINISHED"}


_classes = (FLOW_OT_LookAtSlice, FLOW_OT_SavePictures)


@bpy.app.handlers.persistent
def forget_views(*_args):
    """``load_post`` handler: the views of the file before are gone."""
    _before.clear()


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.app.handlers.load_post.append(forget_views)


def unregister():
    for old in [h for h in bpy.app.handlers.load_post
                if getattr(h, "__name__", "") == forget_views.__name__
                and getattr(h, "__module__", "") == forget_views.__module__]:
        bpy.app.handlers.load_post.remove(old)
    _before.clear()
    from .utils import unregister_classes

    # Ends a running modal first: Blender frees one of an unregistered class
    # without calling its cancel().
    unregister_classes(_classes)
