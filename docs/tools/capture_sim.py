"""Scene states for the simulation, baking and export screenshots.

Passed to ``blender_addon/capture.sh --pre-python`` (through
``docs/tools/screenshots.py``). It builds the scene of ``capture_scene.py``
and then puts it in the state ``PPF_CAPTURE_SIM`` names:

``fetched``
    The cloth holds a playback cache, as it does after **Fetch All
    Animation**, so the bake, clear and export buttons are enabled. The
    cache is a few frames of a made-up droop written by the script, so no
    solver is needed.

``renamed``
    The same cache, in a ``.blend`` that was then copied under another
    name, so the Solver panel reports the missing data folder and offers
    to migrate it.

``statistics``
    The ``fetched`` state with a made-up statistics cache for the cloth, as
    the solver writes it, so **Object Statistics** shows values.

``boxes``
    The **MCP Server** and **JupyterLab** boxes of the Solver panel are
    open, at their default values.
"""

import os
import shutil

import numpy
import bpy

from bl_ext.user_default.ppf_contact_solver.core import pc2
from bl_ext.user_default.ppf_contact_solver.core.uuid_registry import (
    _OBJ_UUID_KEY,
)
from bl_ext.user_default.ppf_contact_solver.models.groups import get_addon_data

# The builders of capture_scene.py, run one by one below so that the cloth
# gets its fixed identifier before a group records it.
with open(os.path.join(os.path.dirname(__file__), "capture_scene.py")) as f:
    exec(compile(f.read().removesuffix("main()\n"), f.name, "exec"))

STATE = os.environ["PPF_CAPTURE_SIM"]
FOLDER = "/tmp/docs-shot"
FRAMES = 8
# A fixed identifier keeps the file names in the screenshots the same from
# one run to the next.
CLOTH_UID = "3f0c6a2e-5b1d-4c8a-9e74-2d6b81f4a9c3"


def _fetched() -> None:
    cloth = bpy.data.objects[CLOTH]
    shutil.rmtree(FOLDER, ignore_errors=True)
    os.makedirs(FOLDER)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(FOLDER, "project.blend"))
    rest = numpy.array([v.co for v in cloth.data.vertices], dtype=numpy.float32)
    droop = numpy.maximum(numpy.hypot(rest[:, 0], rest[:, 1]) - 0.4, 0.0)
    frames = []
    for i in range(FRAMES):
        pos = rest.copy()
        pos[:, 2] -= droop * 0.6 * i / (FRAMES - 1)
        frames.append(pos)
    path = pc2.get_pc2_path(CLOTH_UID)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pc2.write_pc2(path, frames, start=1.0)
    pc2.setup_mesh_cache_modifier(cloth, path, frame_start=1.0)
    bpy.context.scene.frame_end = FRAMES
    bpy.context.scene.frame_set(FRAMES)


def _statistics() -> None:
    """A manifest and one frame per fetched frame, in the solver's format."""
    import cbor2
    from bl_ext.user_default.ppf_contact_solver.core import statistics_cache as cache

    # Every channel but the two a rod has.
    mask = ((1 << len(cache.CHANNELS)) - 1) & ~((1 << 6) | (1 << 7))
    manifest = cbor2.dumps({
        "version": cache.STATISTICS_VERSION, "kind": cache.MANIFEST_KIND,
        "payload": {"objects": [{"object_index": 0, "object_uuid": CLOTH_UID,
                                 "supported_channels": mask}]}})
    decoded = cache.install_manifest(manifest)
    for i in range(FRAMES):
        t = i / 24.0
        record = {
            "object_index": 0, "valid_channels": mask,
            "location": [0.0, 0.0, -0.1 * i / (FRAMES - 1)],
            "volume": 0.0, "surface_area": 1.26 + 0.01 * i,
            "area_stretch": 1.0 + 0.004 * i, "rod_length": 0.0, "length_stretch": 0.0,
            "velocity": [0.0, 0.0, -0.8 * t], "speed": 0.8 * t,
            "acceleration": [0.0, 0.0, -9.8], "acceleration_magnitude": 9.8,
            "angular_velocity": [0.0, 0.0, 0.0], "angular_speed": 0.0,
            "angular_axis": [0.0, 0.0, 1.0], "volume_stretch": 1.0,
            "contact_count": 0,
        }
        blob = cbor2.dumps({
            "version": cache.STATISTICS_VERSION, "kind": cache.FRAME_KIND,
            "payload": {"solver_frame": i, "time_seconds": t, "objects": [record]}})
        cache.write_frame_blob(blob, decoded, max_solver_frame=FRAMES - 1)


def _make_hideable(cls) -> None:
    """The capture hides the panels it is not shooting by replacing their
    ``poll``, which Blender calls only on a class registered with one."""
    if "poll" in cls.__dict__:
        return
    bpy.utils.unregister_class(cls)
    cls.poll = classmethod(lambda cls, context: True)
    bpy.utils.register_class(cls)


def _still_viewport() -> None:
    """The panel is cropped to what changes when it stops drawing, so a
    viewport that redraws differently each frame would widen the crop."""
    for area in bpy.context.window_manager.windows[0].screen.areas:
        if area.type == "VIEW_3D":
            area.spaces.active.overlay.show_overlays = False
            area.spaces.active.show_gizmo = False
            # Look away from the scene: the objects are not the subject.
            area.spaces.active.region_3d.view_location = (500.0, 500.0, 500.0)


_make_hideable(bpy.types.DYNAMICS_PT_Groups)
_make_hideable(bpy.types.EXAMPLES_PT_Examples)
_still_viewport()
_clear_default_scene()
_build_meshes()
bpy.data.objects[CLOTH][_OBJ_UUID_KEY] = CLOTH_UID
_assign_groups()

if STATE == "boxes":
    state = get_addon_data().state
    state.show_mcp = True
    state.show_jupyter = True
else:
    _fetched()
    if STATE == "statistics":
        _statistics()
    # Select the cloth in its group's list, which the per-group bake row
    # acts on.
    get_addon_data().object_group_0.assigned_objects_index = 0
    if STATE == "renamed":
        bpy.ops.wm.save_as_mainfile(
            filepath=os.path.join(FOLDER, "project_baked.blend"), copy=False)
