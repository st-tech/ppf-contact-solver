"""Seed the scene behind the Scene Configuration screenshots.

Passed to ``blender_addon/capture.sh --pre-python`` (see
``docs/tools/shots/params.toml``). ``PPF_CAPTURE_VIEW`` picks what the panel
holds:

``scene`` (default)
    The draped sheet of ``capture_scene.py`` with default settings.
``profile``
    A scene profile file loaded, so the profile row shows its dropdown.
``colliders``
    A wall and a sphere in the Invisible Colliders list.
``keyframes``
    One sphere collider with keyframes at frames 60 and 120.
``force_fields``
    A turbulence field, a wind field and a force field script.

The sections a figure is about stay closed here; an action script opens
them, so that the capture can crop to what opened.
"""

import os
import runpy
import sys
import tempfile

import bpy

_HERE = os.path.dirname(os.path.abspath(__file__))
VIEW = os.environ.get("PPF_CAPTURE_VIEW", "scene")

runpy.run_path(os.path.join(_HERE, "capture_scene.py"), run_name="__main__")

_PKG = next(n.removesuffix(".ui.solver") for n in sys.modules
            if n.endswith(".ui.solver"))
groups_mod = __import__(_PKG + ".models.groups", fromlist=["x"])
from bl_ext.user_default.ppf_contact_solver.ops.api import solver

state = groups_mod.get_addon_data(bpy.context.scene).state


def _profile() -> None:
    path = os.path.join(tempfile.mkdtemp(), "scene.toml")
    with open(path, "w") as f:
        f.write("[Default]\nframe_count = 180\n\n[Windy]\nframe_count = 240\n")
    state.scene_profile_path = path
    state.scene_profile_selection = "Default"


def _colliders() -> None:
    bpy.ops.scene.add_invisible_collider(collider_type="WALL")
    bpy.ops.scene.add_invisible_collider(collider_type="SPHERE")
    state.invisible_colliders_index = 0


def _keyframes() -> None:
    bpy.ops.scene.add_invisible_collider(collider_type="SPHERE")
    collider = state.invisible_colliders[0]
    collider.name = "Shrinking Ball"
    scene = bpy.context.scene
    # The radius holds at 1.0 to frame 60, then ramps to 0.5 by frame 120.
    for frame, radius, hold in ((60, 1.0, True), (120, 0.5, False)):
        scene.frame_set(frame)
        bpy.ops.scene.add_collider_keyframe()
        key = collider.keyframes[collider.keyframes_index]
        key.radius = radius
        key.use_hold = hold
    scene.frame_set(1)


def _force_fields() -> None:
    for kind, x in (("TURBULENCE", -2.0), ("WIND", 2.0)):
        bpy.ops.object.effector_add(type=kind, location=(x, 0.0, 1.0))
        bpy.context.active_object.name = kind.title()
        if kind == "TURBULENCE":
            bpy.context.active_object.field.size = 1.0
    bpy.ops.scene.force_field_new_script()
    state.force_field_visualize = True


{
    "scene": lambda: None,
    "profile": _profile,
    "colliders": _colliders,
    "keyframes": _keyframes,
    "force_fields": _force_fields,
}[VIEW]()
if os.environ.get("PPF_CAPTURE_ONLY"):
    runpy.run_path(os.path.join(_HERE, "capture_only.py"),
                   init_globals={"KEEP": os.environ["PPF_CAPTURE_ONLY"]})
print(f"capture_params: view {VIEW}")
