"""Seed the garment pictures of the Tailor Mode page from an example script.

``PPF_CAPTURE_GARMENT`` names a script under ``examples/blender``;
``PPF_CAPTURE_STAGE`` is ``pieces`` (the sewn pieces pulled apart) or
``finished`` (the finished view). No simulation.
"""

import os
import runpy

import bpy

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bl_ext.user_default.ppf_contact_solver.models.groups import get_addon_data

# The skirt's pieces in the exploded view: how far each moves, and its colour.
PIECES = {"Front": ((0.0, -0.22, 0.0), (0.04, 0.16, 0.55)),
          "Back L": ((0.16, 0.22, 0.0), (0.03, 0.36, 0.30)),
          "Back R": ((-0.16, 0.22, 0.0), (0.36, 0.10, 0.34)),
          "Waistband": ((0.0, 0.0, 0.14), (0.62, 0.20, 0.04))}

for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
runpy.run_path(os.path.join(_ROOT, "examples", "blender", os.environ["PPF_CAPTURE_GARMENT"]), run_name="__main__")
stage = os.environ["PPF_CAPTURE_STAGE"]
for obj in list(bpy.data.objects):
    if obj.name.startswith("Studio") or obj.name == "Necklace":
        bpy.data.objects.remove(obj, do_unlink=True)
    elif obj.type != "MESH":
        continue
    elif stage == "pieces":
        if obj.name in PIECES:
            obj.location, colour = PIECES[obj.name]
            obj.color = (*colour, 1.0)
        elif obj.name.startswith("Skirt"):
            bpy.data.objects.remove(obj, do_unlink=True)
        else:
            obj.color = (0.55, 0.42, 0.33, 1.0) if obj.name == "Form" else (0.8, 0.8, 0.78, 1.0)
    elif obj.hide_render and obj.name != "Waistband":
        obj.hide_set(True)  # the cut pieces lie inside the finished garment
bpy.ops.object.select_all(action="DESELECT")
if stage == "finished":
    get_addon_data(bpy.context.scene).state.hide_snaps = True
for window in bpy.context.window_manager.windows:
    for area in window.screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.shading.type = "SOLID"
            space.shading.color_type = "OBJECT" if stage == "pieces" else "MATERIAL"
            space.shading.background_type = "VIEWPORT"
            space.shading.background_color = (0.62, 0.64, 0.68)
            space.show_region_ui = False
            space.overlay.show_overlays = False
            space.show_region_header = False
            space.show_region_tool_header = False
            space.show_region_toolbar = False
            space.show_gizmo = False
