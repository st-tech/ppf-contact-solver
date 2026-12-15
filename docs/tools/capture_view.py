"""Seed the scenes behind the viewport and Snap and Merge screenshots.

Passed to ``blender_addon/capture.sh --pre-python`` (see
``docs/tools/shots/view.toml``); ``action_frame.py`` then frames the
viewport. ``PPF_CAPTURE_VIEW`` picks the scene:

``snap_panel`` / ``snap_before``
    Two grids, chosen as Object A and Object B, not yet snapped.
``snap_pairs``
    The snapped pair, listed and selected in the Merge Pairs box.
``snap_after``
    The same after Snap A to B.
``snap_stitch``
    The snapped pair with Object A moved down, so the stitch lines show.
``wall`` / ``spheres``
    Invisible collider previews.
``overlay``
    A cube tinted by its group's overlay color.
"""

import os
import runpy

import bpy

_HERE = os.path.dirname(os.path.abspath(__file__))
VIEW = os.environ["PPF_CAPTURE_VIEW"]

from bl_ext.user_default.ppf_contact_solver.models.groups import get_addon_data
from bl_ext.user_default.ppf_contact_solver.ops.api import solver


def clear() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def state():
    return get_addon_data(bpy.context.scene).state


def patches(snap: bool, lower: bool = False) -> None:
    for name, x in (("PatchB", 0.0), ("PatchA", 2.6)):
        bpy.ops.mesh.primitive_grid_add(
            size=2.0, x_subdivisions=5, y_subdivisions=5, location=(x, 0.0, 0.0)
        )
        bpy.context.active_object.name = name
        group = solver.create_group(name, type="SHELL")
        group.add(name)
        # PatchB blue, PatchA magenta, so the two read apart in the figures.
        color = (0.75, 0.0, 0.75) if name == "PatchA" else (0.05, 0.2, 0.85)
        group.set_overlay_color(*color, 0.9)
    if snap:
        solver.snap("PatchA", "PatchB")
    if lower:
        bpy.data.objects["PatchA"].location.z -= 0.8
    for slot, name in (("snap_object_a", "PatchA"), ("snap_object_b", "PatchB")):
        uuid = next(
            a.uuid
            for index in (0, 1)
            for a in getattr(get_addon_data(bpy.context.scene),
                             f"object_group_{index}").assigned_objects
            if a.name == name
        )
        setattr(state(), slot, uuid)


def colliders(kind: str) -> None:
    if kind == "wall":
        # The panel's own operator, so the preview starts on.
        bpy.ops.scene.add_invisible_collider(collider_type="WALL")
        return
    for x, invert, hemisphere in ((-3.0, False, False), (0.0, True, False),
                                  (3.0, False, True)):
        bpy.ops.scene.add_invisible_collider(collider_type="SPHERE")
        item = state().invisible_colliders[-1]
        item.position = (x, 0.0, 0.0)
        item.invert = invert
        item.hemisphere = hemisphere


def overlay() -> None:
    bpy.ops.mesh.primitive_cube_add(size=2.0)
    bpy.context.active_object.name = "Cloth"
    bpy.context.active_object.show_wire = True
    solver.create_group("Cloth", type="SHELL").add("Cloth")
    # Studio lighting leaves a face unshaded in software rendering, so the cube
    # is drawn flat, with its edges shown to tell the faces apart.
    for area in bpy.context.window.screen.areas:
        if area.type == "VIEW_3D":
            area.spaces.active.shading.light = "FLAT"


clear()
{
    "snap_panel": lambda: patches(snap=False),
    "snap_before": lambda: patches(snap=False),
    "snap_after": lambda: patches(snap=True),
    "snap_pairs": lambda: patches(snap=True),
    "snap_stitch": lambda: patches(snap=True, lower=True),
    "wall": lambda: colliders("wall"),
    "spheres": lambda: colliders("spheres"),
    "overlay": overlay,
}[VIEW]()
bpy.ops.object.select_all(action="DESELECT")
if VIEW == "snap_pairs":
    state().merge_pairs_index = 0
if VIEW in ("snap_panel", "snap_pairs"):
    # Keep the objects off screen: a changing viewport pixel widens the crop.
    for obj in bpy.data.objects:
        obj.location.x += 500.0
print(f"capture_view: view {VIEW}")

if os.environ.get("PPF_CAPTURE_ONLY"):
    runpy.run_path(os.path.join(_HERE, "capture_only.py"),
                   init_globals={"KEEP": os.environ["PPF_CAPTURE_ONLY"]})
