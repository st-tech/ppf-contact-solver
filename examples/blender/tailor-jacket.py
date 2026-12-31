# File: tailor-jacket.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Launch inside Blender (Scripting workspace, or
# `blender --python examples/blender/tailor-jacket.py`) to tailor a jacket.
#
# A single-breasted sack jacket, drafted flat to the figure's own measures. Each
# piece is cut in metres and keeps its flat shape as the "Pattern" UV map, which is
# its rest shape; the pieces start close round the dressed figure and the seams draw
# them together over a shirt and trousers. The "Pressed" shape key holds the folds the iron leaves, so the
# lapel stays turned over. Canvas in the chest and tape in the hems are a bend map.
# Nothing is pinned: the jacket hangs from the shoulders. The seams:
#   Centre back, Front side, Back side, Shoulder   the body, down to the vent
#   Dart                                           the waist of each front, a piece sewn to itself
#   Cap, Under                                     the sleeves into the armholes
#   Sleeve front, Sleeve back                      upper sleeve to under sleeve
#   Collar, Collar fold, Gorge                     stand to neck, fall to stand and lapel
#   Flap, Welt, Button                             pockets on the face, the closed button
# The figure stands with its arms out until the jacket is sewn, then lowers them: the
# folds are what the wool does on the way. Transfer and Run as usual; the seams are
# listed under Tailor. "Finished View" is the jacket to look at: it follows the pieces
# on every frame, seams joined, 2 mm thick. The pieces are left out of the render.
# The figure is the same in every Tailor example, which each run on their own.

EXAMPLE = "tailor-jacket"

import math

import bpy
import numpy as np



def _resolve_solver():
    # Look up the addon under whichever extension repo Blender installed
    # it into (`user_default` for Install-from-Disk, or the remote repo
    # id when installed from a hosted repository).
    import addon_utils
    import importlib
    name = next(
        (m.__name__ for m in addon_utils.modules()
         if m.__name__.endswith(".ppf_contact_solver")),
        None,
    )
    if name is None:
        raise ImportError(
            "ZOZO's Contact Solver addon not found; enable it in "
            "Preferences > Add-ons first."
        )
    return importlib.import_module(f"{name}.ops.api").solver


def _remove_example_data() -> None:
    """Delete what an earlier run made: every object, mesh, material, light and camera tagged with this example's key."""
    for obj in [o for o in bpy.data.objects if o.get("ppf_example") == EXAMPLE]:
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data is not None and data.users == 0:
            for collection in (bpy.data.meshes, bpy.data.lights, bpy.data.cameras):
                if data.name in collection and collection[data.name] == data:
                    collection.remove(data)
                    break                     # the struct is gone now: touch it no more
    for material in [m for m in bpy.data.materials if m.get("ppf_example") == EXAMPLE and m.users == 0]:
        bpy.data.materials.remove(material)
    for tree in [t for t in bpy.data.node_groups if t.get("ppf_example") == EXAMPLE and t.users == 0]:
        bpy.data.node_groups.remove(tree)


def _make_object(name, verts, faces, smooth=True):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in verts], [], faces)
    if smooth:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    obj = bpy.data.objects.new(name, mesh)
    obj["ppf_example"] = EXAMPLE
    bpy.context.scene.collection.objects.link(obj)
    return obj


def tailor_material(obj, color, roughness=0.85, sheen=0.0, bump=0.0, scale=400.0, name=None):
    """Give *obj* a cloth shader of the given colour (also its colour in the solid viewport).

    *bump* is the strength of a fine weave relief, *scale* its density per metre."""
    material = bpy.data.materials.new(name or obj.name)
    material["ppf_example"] = EXAMPLE
    material.diffuse_color = (*color, 1.0)
    tree = material.node_tree
    if tree is not None:
        shader = tree.nodes.get("Principled BSDF")
        if shader is not None:
            shader.inputs["Base Color"].default_value = (*color, 1.0)
            shader.inputs["Roughness"].default_value = roughness
            shader.inputs["Sheen Weight"].default_value = sheen
            shader.inputs["Sheen Roughness"].default_value = 0.5
            if bump > 0.0:
                coords = tree.nodes.new("ShaderNodeTexCoord")
                texture = tree.nodes.new("ShaderNodeTexNoise")
                texture.inputs["Scale"].default_value = scale
                texture.inputs["Detail"].default_value = 3.0
                weave = tree.nodes.new("ShaderNodeTexChecker")
                weave.inputs["Scale"].default_value = scale * 0.9
                mixed = tree.nodes.new("ShaderNodeMath")
                mixed.operation = "ADD"
                tree.links.new(coords.outputs["Generated"], weave.inputs["Vector"])
                relief = tree.nodes.new("ShaderNodeBump")
                relief.inputs["Strength"].default_value = bump
                relief.inputs["Distance"].default_value = 0.002
                tree.links.new(coords.outputs["Generated"], texture.inputs["Vector"])
                tree.links.new(texture.outputs["Fac"], mixed.inputs[0])
                tree.links.new(weave.outputs["Fac"], mixed.inputs[1])
                tree.links.new(mixed.outputs["Value"], relief.inputs["Height"])
                tree.links.new(relief.outputs["Normal"], shader.inputs["Normal"])
    obj.data.materials.clear()
    obj.data.materials.append(material)
    return material


# --- body:begin (shared human body generator; spliced into the examples by splice.py) ---
# Version 2.7 (2026-12-25; 2.1: close_hands(), 2.2: no face twice after pose(), 2.3: a figure of wood, 2.4: a plain head, 2.5: its joint smooth, 2.6: worn shoes; pose() bows, bends the elbows and takes another step; 2.7: and bends the knees): the clothes are the same for any number of threads; dressed().nearest(p); trimming() for materials.
# A full human figure in the manner of a shop-window mannequin: one quad control cage, written down as points on the skin
# (rings with edge flow round the shoulder, bust, waist, crotch, knee, neck, mouth and eyes; fingers and toes branch off
# the last ring of the palm and the foot), mirrored in x and smoothed by Catmull-Clark subdivision. Pure bpy / bmesh /
# mathutils / numpy, no external assets. Front is -Y, up is +Z, the soles are on z = 0, the arms hang in an A-pose.
#
#   body = build_body("female")           # or "male"; Body.obj is the Blender object
#   body.landmarks["waist_z"], body.landmarks["shoulder_r"], ...
#   body.circumference(z)                 # girth of the torso (or both legs) at height z
#   body.surface(x, y, z, lift=0.0)       # (point, normal) where the ray from the body axis
#                                         # through (x, y) at height z leaves the surface
#   body.surface_point(x, y, z, lift)     # the point alone
#   body.underlayer("camisole"|"tank"|"tee"|"undershirt", bottom=None)   # a static fitted top under the garments,
#                                         # .underlayer_bottom_z is its hem; keep a lower garment's top edge 2 cm below it
import math as _m
import time as _time

import bpy
import numpy as np

bmesh = Vector = BVHTree = None      # Blender's own modules, imported by the first build_body (see _late)

BODY_SPECS = {
    # height and the girths measured on the built figure (metres): bust/chest at the bust landmark, waist at the
    # natural waist, hip at the fullest point of the seat
    "female": {"height": 1.69, "bust": 0.87, "waist": 0.68, "hip": 0.98},
    "male": {"height": 1.79, "bust": 0.93, "waist": 0.82, "hip": 1.04},
}


_BODY_LANDMARKS = {
    "female": dict(crotch_z=0.78, hip_z=0.85, high_hip_z=0.99, waist_z=1.055, underbust_z=1.17, bust_z=1.235, armpit_z=1.25,
                   shoulder_z=1.368, neck_base_z=1.415, chin_z=1.478, crown_z=1.69, knee_z=0.48, ankle_z=0.08, shoulder_x=0.178,
                   heel_x=0.115),
    "male": dict(crotch_z=0.83, hip_z=0.90, high_hip_z=1.04, waist_z=1.12, underbust_z=1.25, bust_z=1.31, armpit_z=1.33,
                 shoulder_z=1.455, neck_base_z=1.500, chin_z=1.560, crown_z=1.79, knee_z=0.52, ankle_z=0.085, shoulder_x=0.205,
                 heel_x=0.13),
}


def _unit(v):
    v = np.array(v, float)
    return v / np.linalg.norm(v)


# ----------------------------------------------------------------------------------------------
# The figures, in centimetres. Every number is a point ON the skin (the cage is solved so that the
# subdivided surface passes through them).
#   trunk: one row per ring, crotch to crown, seven stations round the half ring, front to back:
#          centre front (y z), princess line (x y z), front armpit line, side, back armpit line,
#          shoulder-blade line, centre back (y z)
#   arm:   outer x z, inner x z, front y, back y, y of the widest place, squareness
#   leg:   the same; foot: dorsum f z, sole f z, half width, side shift, squareness (f along the foot)
# ----------------------------------------------------------------------------------------------
_BODY_FIG = {}
_BODY_FIG["female"] = dict(
    trunk=[
        (-8.8, 81.0, 5.6, -10.3, 83.0, 12.4, -8.9, 86.0, 17.6, .2, 87.0, 14.3, 9.4, 84.4, 8.0, 11.7, 81.8, 8.6, 80.6),
        (-9.7, 85.5, 6.0, -10.7, 87.0, 12.7, -8.4, 89.3, 17.4, .2, 90.4, 14.2, 9.6, 88.3, 8.0, 12.9, 86.6, 11.2, 85.7),
        (-10.2, 90.5, 6.2, -10.5, 91.3, 12.4, -7.8, 93.0, 16.6, .1, 93.8, 13.3, 8.5, 92.4, 7.6, 11.9, 91.5, 10.8, 91.0),
        (-10.3, 95.5, 6.0, -10.1, 96.0, 11.8, -7.3, 97.0, 15.2, -.1, 97.4, 12.1, 7.0, 96.6, 6.8, 9.7, 96.0, 9.0, 96.0),
        (-9.8, 100.5, 5.7, -9.4, 100.7, 10.8, -6.7, 101.0, 13.6, -.4, 101.2, 10.9, 5.5, 101.0, 6.1, 7.7, 100.7, 7.2, 100.7),
        (-9.2, 105.5, 5.4, -8.8, 105.5, 10.1, -6.2, 105.5, 12.5, -.5, 105.5, 10.1, 4.9, 105.5, 5.7, 6.9, 105.5, 6.3, 105.5),
        (-8.9, 110.5, 5.5, -8.5, 110.5, 10.1, -6.1, 110.3, 12.6, -.3, 110.2, 10.2, 5.3, 110.3, 5.8, 7.5, 110.5, 6.9, 110.5),
        (-8.9, 115.2, 6.0, -8.9, 115.0, 10.7, -6.3, 114.6, 13.1, .0, 114.4, 10.8, 6.0, 114.6, 6.0, 8.4, 115.0, 7.8, 115.2),
        (-9.0, 119.4, 7.2, -10.7, 119.0, 11.9, -6.9, 118.8, 13.5, .3, 118.6, 11.4, 6.7, 118.8, 6.4, 9.2, 119.2, 8.5, 119.6),
        (-8.9, 123.2, 8.0, -12.2, 122.8, 12.8, -7.3, 122.8, 13.7, .5, 122.7, 12.0, 7.1, 122.9, 6.8, 9.7, 123.4, 9.0, 124.0),
        (-8.5, 127.0, 7.9, -11.1, 126.8, 13.8, -7.0, 126.3, 14.2, .7, 127.0, 13.3, 7.3, 126.6, 7.1, 10.0, 127.6, 9.3, 128.4),
        (-7.5, 130.6, 7.6, -9.0, 130.4, 14.9, -6.1, 130.0, 15.2, .8, 130.8, 14.5, 7.0, 130.4, 7.4, 9.8, 131.6, 9.3, 132.4),
        (-6.4, 133.8, 7.3, -7.1, 133.8, 15.5, -4.9, 133.4, 16.0, 1.0, 134.4, 14.9, 6.4, 134.0, 7.4, 9.1, 135.2, 8.8, 136.0),
        (-5.5, 136.6, 6.7, -5.3, 137.0, 14.8, -2.9, 136.6, 15.8, 1.2, 138.4, 14.4, 5.2, 137.1, 7.0, 8.0, 138.4, 8.2, 139.2),
        (-5.0, 138.7, 5.2, -3.8, 139.5, 9.7, -1.6, 139.4, 11.0, 1.4, 139.9, 9.6, 4.5, 140.2, 5.4, 6.9, 141.2, 7.5, 141.9),
        (-4.7, 140.7, 3.6, -3.7, 141.4, 6.1, -1.3, 142.0, 7.1, 1.5, 142.1, 6.1, 4.3, 143.0, 3.6, 6.2, 143.9, 6.9, 144.4),
        (-4.6, 143.2, 3.0, -3.8, 143.8, 5.0, -1.5, 144.7, 5.6, 1.2, 145.7, 4.9, 3.9, 146.3, 2.9, 5.6, 147.0, 6.2, 147.3),
        (-4.7, 145.6, 2.7, -4.1, 146.0, 4.7, -2.0, 147.2, 5.3, .9, 148.8, 4.7, 3.7, 149.8, 2.8, 5.4, 150.5, 6.0, 150.8)],
    head=(147.8, 1.0, 1.0, 1.0, 0.0, 0.0),
    crotch=[(-5.4, 78.7), (0.0, 77.8), (5.0, 78.3)],
    arm=[
        (18.4, 137.1, 15.1, 125.9, -5.2, 6.1, .6, 2.0), (20.9, 134.7, 16.1, 124.8, -4.9, 5.5, .5, 2.0),
        (23.3, 131.0, 17.2, 123.5, -4.5, 4.9, .4, 2.0), (25.6, 126.9, 18.7, 121.7, -4.2, 4.5, .3, 2.0),
        (28.8, 121.6, 21.8, 117.2, -4.1, 4.2, .2, 2.0), (31.7, 116.6, 25.3, 112.4, -4.0, 4.0, .2, 2.0),
        (34.1, 112.4, 28.3, 108.5, -3.8, 3.9, .2, 2.0), (36.3, 108.9, 30.2, 105.2, -3.9, 3.7, .0, 2.0),
        (39.5, 104.5, 33.1, 100.4, -4.3, 3.0, -.5, 2.0), (42.3, 100.0, 36.6, 96.2, -4.5, 2.0, -1.1, 2.0),
        (45.2, 95.3, 40.6, 92.0, -4.6, 1.0, -1.8, 2.1), (47.6, 90.8, 44.2, 88.2, -5.2, .4, -2.4, 2.3)],
    hand=1.0,
    leg=[
        (17.6, 82.4, .8, 76.0, -9.6, 9.9, .2, 2.0), (17.6, 77.0, 1.3, 72.2, -9.4, 9.0, .0, 2.0),
        (17.3, 69.5, 2.0, 67.0, -8.9, 7.9, -.2, 2.0), (16.7, 61.0, 3.1, 60.0, -7.9, 7.0, -.2, 2.0),
        (16.0, 53.5, 4.4, 53.5, -6.7, 6.2, -.3, 2.0), (15.5, 48.0, 5.1, 48.0, -6.2, 5.4, -.4, 2.0),
        (15.3, 43.0, 5.3, 43.0, -5.0, 6.0, .3, 2.0), (15.9, 36.0, 5.5, 35.0, -3.7, 7.6, 1.7, 2.0),
        (15.3, 28.0, 6.7, 27.0, -2.6, 7.0, 2.0, 2.0), (14.4, 19.5, 8.3, 19.5, -1.5, 5.9, 2.1, 2.0),
        (14.2, 12.5, 8.7, 12.5, -1.1, 5.6, 2.2, 2.0)],
    ankle=(11.45, 2.2), foot=1.0)
_BODY_FIG["male"] = dict(
    trunk=[
        (-8.9, 85.6, 5.7, -10.2, 87.6, 12.5, -8.9, 90.6, 17.4, .2, 91.6, 14.5, 9.9, 89.3, 8.0, 12.6, 86.8, 9.8, 85.6),
        (-9.7, 90.5, 6.0, -10.3, 92.0, 12.5, -8.5, 94.3, 17.0, .2, 95.3, 14.2, 10.1, 93.3, 8.0, 13.7, 92.0, 11.8, 91.2),
        (-9.9, 96.0, 6.2, -10.0, 96.8, 12.1, -7.8, 98.5, 16.1, .1, 99.2, 13.2, 8.7, 97.8, 7.6, 12.5, 97.0, 11.2, 96.6),
        (-10.2, 101.5, 6.2, -10.1, 102.0, 11.8, -7.6, 103.0, 15.4, .0, 103.4, 12.5, 7.5, 102.6, 7.0, 10.3, 102.0, 9.7, 102.0),
        (-10.6, 107.0, 6.1, -10.4, 107.0, 11.5, -7.9, 107.4, 14.4, -.1, 107.6, 11.8, 7.2, 107.2, 6.6, 9.4, 107.0, 8.7, 107.0),
        (-10.7, 112.0, 6.1, -10.5, 112.0, 11.5, -8.0, 112.0, 14.2, -.1, 112.0, 11.7, 7.2, 112.0, 6.5, 9.2, 112.0, 8.5, 112.0),
        (-10.4, 117.5, 6.3, -10.2, 117.4, 11.9, -7.7, 117.2, 15.0, .0, 117.0, 12.3, 7.2, 117.2, 6.8, 9.4, 117.4, 8.7, 117.5),
        (-10.2, 122.5, 6.7, -10.4, 122.3, 12.4, -7.8, 122.0, 15.4, .2, 121.8, 12.9, 7.6, 122.0, 7.1, 9.8, 122.4, 9.0, 122.6),
        (-9.9, 126.9, 7.2, -10.7, 126.4, 13.3, -7.9, 126.2, 16.0, .4, 126.0, 13.6, 7.8, 126.3, 7.5, 10.0, 126.8, 9.2, 127.2),
        (-9.7, 131.0, 7.8, -11.4, 130.2, 14.4, -8.4, 130.0, 16.6, .6, 130.2, 14.6, 8.0, 130.4, 8.0, 10.2, 131.1, 9.4, 131.7),
        (-9.4, 134.8, 8.1, -11.2, 134.2, 15.8, -8.3, 133.8, 17.0, .8, 134.8, 16.3, 8.1, 134.2, 8.4, 10.4, 135.2, 9.6, 136.0),
        (-8.9, 138.5, 8.2, -10.5, 138.3, 17.1, -7.6, 137.9, 18.2, .9, 139.2, 17.4, 8.0, 138.4, 8.9, 10.6, 139.5, 9.9, 140.3),
        (-7.8, 141.9, 8.0, -8.7, 142.2, 17.7, -6.2, 141.9, 18.9, 1.1, 143.4, 17.8, 7.5, 142.4, 8.9, 10.0, 143.6, 9.8, 144.2),
        (-6.8, 144.8, 7.4, -6.7, 145.5, 17.0, -4.0, 146.0, 18.5, 1.3, 148.8, 17.0, 6.6, 146.8, 8.5, 9.1, 147.3, 9.4, 147.8),
        (-6.2, 147.0, 6.0, -5.1, 147.9, 11.4, -2.4, 148.4, 13.0, 1.6, 150.0, 11.5, 5.6, 149.4, 6.7, 8.2, 150.3, 8.8, 150.7),
        (-5.49, 149.1, 4.2, -4.44, 149.8, 7.35, -1.67, 150.5, 8.4, 1.76, 151.3, 7.35, 5.11, 151.8, 4.2, 7.21, 152.7, 7.88, 153.1),
        (-4.95, 151.2, 3.2, -4.15, 151.8, 5.42, -1.58, 153, 6.04, 1.44, 154, 5.33, 4.37, 154.8, 3.11, 6.15, 155.5, 6.86, 155.8),
        (-5.13, 153, 2.93, -4.51, 153.4, 5.15, -2.02, 155.2, 5.77, 1.18, 156.9, 5.15, 4.2, 158.1, 3.02, 5.97, 158.9, 6.59, 159.2)],
    head=(155.0, 1.07, 1.09, 1.132, 0.3, .12),
    crotch=[(-5.4, 83.6), (0.0, 82.6), (5.0, 83.2)],
    arm=[
        (22.0, 147.9, 17.7, 133.7, -6.5, 6.9, .6, 2.0), (25.5, 144.2, 18.9, 132.6, -6.2, 6.4, .5, 2.0),
        (28.0, 139.8, 20.2, 131.2, -5.7, 5.8, .4, 2.0), (30.2, 135.3, 21.8, 129.1, -5.3, 5.4, .3, 2.0),
        (33.5, 129.2, 25.2, 123.4, -5.1, 5.0, .2, 2.0), (36.6, 124.0, 29.0, 118.7, -4.8, 4.8, .2, 2.0),
        (39.2, 119.8, 32.4, 115.1, -4.4, 4.6, .2, 2.0), (41.7, 116.0, 34.8, 111.6, -4.5, 4.3, .0, 2.0),
        (45.1, 111.8, 38.0, 106.6, -5.1, 3.5, -.6, 2.0), (48.5, 107.3, 42.2, 102.5, -5.2, 2.4, -1.3, 2.0),
        (52.0, 102.4, 46.9, 98.3, -5.3, 1.3, -2.0, 2.1), (54.9, 98.0, 51.1, 94.8, -5.9, .6, -2.7, 2.3)],
    hand=1.08,
    leg=[
        (17.4, 87.0, .5, 80.8, -9.8, 10.7, .2, 2.0), (17.4, 82.0, .7, 76.8, -9.6, 9.3, .0, 2.0),
        (17.2, 74.5, 1.1, 72.0, -9.3, 8.4, -.2, 2.0), (17.0, 65.5, 2.7, 64.5, -8.4, 7.4, -.2, 2.0),
        (16.8, 57.5, 4.6, 57.5, -7.1, 6.5, -.3, 2.0), (16.7, 52.0, 5.7, 52.0, -6.6, 5.6, -.4, 2.0),
        (16.8, 46.5, 6.0, 46.5, -5.4, 6.4, .3, 2.0), (17.7, 39.0, 6.1, 38.0, -3.9, 8.4, 1.8, 2.0),
        (17.1, 30.0, 7.4, 29.0, -2.8, 7.6, 2.1, 2.0), (16.1, 21.0, 9.4, 21.0, -1.6, 6.3, 2.1, 2.0),
        (16.0, 13.5, 9.9, 13.5, -1.2, 5.9, 2.2, 2.0)],
    ankle=(12.95, 2.2), foot=1.1)

_BODY_HEAD = [  # rows as in the trunk, from under the jaw to the crown; figure["head"] places and scales it
    (-6.6, 147.0, 2.2, -5.6, 147.3, 4.3, -2.7, 148.8, 5.6, .9, 151.2, 5.1, 3.9, 152.5, 3.0, 6.0, 153.1, 6.7, 153.3),
    (-8.6, 148.2, 2.2, -7.5, 148.5, 4.9, -3.6, 150.0, 6.3, .9, 152.6, 5.7, 4.6, 154.2, 3.4, 7.2, 154.8, 8.0, 155.0),
    (-9.1, 149.7, 2.5, -7.9, 149.9, 5.3, -4.0, 151.2, 6.7, .8, 153.6, 6.1, 5.0, 155.4, 3.7, 7.9, 156.1, 8.7, 156.3),
    (-9.2, 151.1, 2.6, -8.1, 151.2, 5.5, -4.2, 152.3, 7.0, .7, 154.6, 6.4, 5.3, 156.4, 3.8, 8.4, 157.2, 9.2, 157.4),
    (-9.2, 151.9, 2.6, -8.2, 152.0, 5.7, -4.3, 153.0, 7.1, .7, 155.3, 6.6, 5.5, 157.2, 3.9, 8.6, 158.0, 9.4, 158.2),
    (-9.3, 152.7, 2.7, -8.2, 152.8, 5.8, -4.4, 153.8, 7.2, .6, 156.0, 6.7, 5.6, 157.9, 4.0, 8.8, 158.7, 9.6, 158.9),
    (-9.3, 154.0, 2.9, -8.3, 154.1, 6.0, -4.5, 155.0, 7.35, .6, 157.0, 6.8, 5.7, 158.7, 4.1, 8.9, 159.5, 9.7, 159.7),
    (-9.3, 155.4, 3.0, -8.3, 155.6, 6.2, -4.6, 156.3, 7.5, .6, 158.1, 6.9, 5.8, 159.6, 4.1, 9.0, 160.5, 9.8, 160.7),
    (-9.2, 157.3, 3.1, -8.2, 157.4, 6.2, -4.6, 158.0, 7.6, .6, 159.5, 7.0, 5.8, 160.8, 4.2, 9.0, 161.7, 9.8, 161.9),
    (-9.2, 159.2, 3.2, -8.2, 159.3, 6.2, -4.6, 159.8, 7.6, .6, 161.0, 7.0, 5.7, 162.1, 4.1, 8.8, 162.9, 9.6, 163.1),
    (-9.4, 161.0, 3.3, -8.4, 161.1, 6.2, -4.6, 161.5, 7.4, .6, 162.5, 6.8, 5.4, 163.4, 4.0, 8.3, 164.1, 9.0, 164.3),
    (-9.1, 163.3, 3.2, -8.1, 163.4, 5.9, -4.4, 163.7, 6.95, .5, 164.4, 6.3, 4.8, 165.1, 3.6, 7.3, 165.6, 7.9, 165.7),
    (-7.8, 165.7, 2.7, -6.9, 165.8, 5.0, -3.7, 166.0, 5.85, .4, 166.4, 5.2, 3.9, 166.8, 3.0, 5.8, 167.1, 6.3, 167.1),
    (-5.4, 167.5, 1.9, -4.8, 167.6, 3.4, -2.6, 167.8, 4.0, .2, 168.0, 3.5, 2.7, 168.1, 2.0, 3.9, 168.1, 4.3, 168.1)]
# what stands out from the smooth head: row -> (centre front, first, second, third column) in cm
_BODY_FACE = {1: (.3, .25, 0, 0), 2: (.15, .1, 0, 0), 3: (.65, .5, 0, 0), 4: (.5, .35, 0, 0), 5: (.8, .5, 0, 0), 6: (.55, .3, 0, 0),
         7: (2.0, .95, 0, 0), 8: (1.4, .4, 0, 0), 9: (.65, -.1, -.55, -.3), 10: (.2, .25, .25, .15)}

_BODY_FOOT = [  # dorsum f z, sole or heel f z, half width, squareness, slant, arch; a foot 24 cm long, f = 0 under the ankle
    (3.9, 9.2, -4.3, 7.4, 3.15, 2.0, 0, 0), (5.3, 7.3, -5.3, 3.5, 3.2, 2.1, 0, 0), (7.0, 6.1, -3.7, .1, 3.15, 2.4, 0, 0),
    (8.8, 5.0, 2.3, .2, 3.4, 2.5, .08, 1.0), (10.6, 3.9, 6.8, .1, 3.9, 2.6, .2, .9), (12.2, 2.95, 10.8, 0.0, 4.35, 2.7, .32, .2)]
_BODY_TOES = [  # base f, side, length, half width, height
    (14.5, -3.05, 4.1, 1.12, 2.1), (14.5, -1.1, 3.9, .74, 1.75), (13.9, .5, 3.6, .70, 1.6), (13.1, 2.0, 3.3, .66, 1.5), (12.1, 3.4, 3.0, .64, 1.4)]
_BODY_FINGERS = [  # base along the hand, across (front < 0), length, radius
    (9.3, -2.85, 7.0, .88), (9.6, -.95, 7.8, .91), (9.4, .95, 7.2, .87), (8.8, 2.75, 5.7, .76)]


def _body_ring(row):
    """The 13 points of a half ring (centre front to centre back) through the seven stations of a trunk row."""
    r = np.asarray(row, float)
    p = np.zeros((7, 3))
    p[0, 1:], p[6, 1:], p[1:6] = r[:2], r[17:], r[2:17].reshape(5, 3)
    q = np.concatenate([p, p[5:0:-1] * [-1, 1, 1]])                       # the whole ring, periodic cubic spline
    n = len(q)
    A = 4 * np.eye(n) + np.roll(np.eye(n), 1, 0) + np.roll(np.eye(n), -1, 0)
    m = np.linalg.solve(A, 3 * (np.roll(q, -1, 0) - np.roll(q, 1, 0)))
    out = np.zeros((13, 3))
    out[::2] = p
    out[1::2] = ((q + np.roll(q, -1, 0)) / 2 + (m - np.roll(m, -1, 0)) / 8)[:6]
    out[[0, 12], 0] = 0.0
    return out


def _body_pow(c, n):
    return np.sign(c) * np.abs(c) ** (2.0 / n)


class _BodyCage:
    """The right half of the control cage: points on the skin and quads; x = 0 is the seam."""

    def __init__(self):
        self.v, self.f = [], []

    def add(self, pts):
        i = len(self.v)
        self.v += [np.asarray(p, float) for p in pts]
        return list(range(i, i + len(pts)))

    def strip(self, a, b, closed=True, flip=False):
        """Quads between two rings; outside is on the left of a -> b seen along a."""
        n = len(a)
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            q = (a[i], a[j], b[j], b[i])
            self.f.append(q[::-1] if flip else q)

    def digit(self, base, rings, tip, flip=False):
        """A finger or a toe: rings of eight from the eight cage points *base*, closed by three quads."""
        prev = base
        for r in rings:
            cur = self.add(r)
            self.strip(prev, cur, flip=flip)
            prev = cur
        c = prev
        for q in ((c[0], c[1], c[2], c[7]), (c[7], c[2], c[3], c[6]), (c[6], c[3], c[4], c[5])):
            self.f.append(q[::-1] if flip else q)


def _body_oct(c, u, w, ru, rw, n=2.0):
    """Eight points round c; the first two on the +u side (u: back of the finger, w: across it)."""
    a = np.radians(-22.5 + 45 * np.arange(8))
    return [c + u * ru * _body_pow(_m.cos(t), n) + w * rw * _body_pow(_m.sin(t), n) for t in a]


def _body_cage(kind, arms=True):
    """(points, quads, landmarks) of the whole cage in metres."""
    S = _BODY_FIG[kind]
    C = _BodyCage()
    L = {}
    rows = [_body_ring(r) for r in S["trunk"]]
    chin, sx, sy, sz, dy, jaw = S["head"]
    skull = np.array([_body_ring(r) for r in _BODY_HEAD])
    ease = np.outer((.05, .3, .8, 1, 1, 1, 1, .6, .3), [0, 0, .25, .7] + [1] * 9)[:, :, None] * .3
    for _ in range(4):                                                    # the rows lie close at the mouth: no ripples over the cheeks
        skull[1:10] += ease * (skull[:9] - 2 * skull[1:10] + skull[2:11])
    for k, q in enumerate(skull):
        q[:4, 1] -= _BODY_FACE.get(k, (0, 0, 0, 0))
        q[:, 0] *= 1 + jaw * _m.exp(-(k / 6.0) ** 2)                      # a man's jaw is wider
        rows.append(np.column_stack([q[:, 0] * sx, q[:, 1] * sy + dy, (q[:, 2] - 147.8) * sz + chin]))
    crown = (dy, (168.95 - 147.8) * sz + chin)
    if not arms:                                                          # the trunk alone keeps the cap of the shoulder
        for r, dx in ((11, 2.2), (12, 1.0)):
            for j, e, y in ((5, .9, -2.9), (6, 0, 1.0), (7, .9, 4.8)):
                rows[r][j, :2] = S["arm"][1][0] - dx - e, y
    ids = [C.add(r) for r in rows]
    # trunk, neck and head; the armhole is columns 4..8 of rows 10..13
    for r in range(len(ids) - 1):
        for j in range(12):
            if arms and 10 <= r < 13 and 4 <= j < 8:
                continue
            C.f.append((ids[r][j], ids[r][j + 1], ids[r + 1][j + 1], ids[r + 1][j]))
    # the crown: a grid of quads inside the last ring (half: 3 x 6)
    top, cy, cz = ids[-1], *crown
    ring = np.array(rows[-1])
    grid = [[None] * 7 for _ in range(4)]                                 # grid[x][y]
    for i in range(4):
        grid[i][0], grid[i][6] = top[i], top[12 - i]
    for j in range(1, 6):
        grid[3][j] = top[3 + j]
    P = lambda i: ring[i]                                                 # noqa: E731
    for i in range(3):
        for j in range(1, 6):
            t = j / 6.0
            side = P(3 + j)
            p = np.array([side[0] * i / 3.0, (1 - t) * P(i)[1] + t * P(12 - i)[1], 0.0])
            ex = _m.hypot(p[0] / ring[:, 0].max(), (p[1] - cy) / (ring[12, 1] - cy if p[1] > cy else cy - ring[0, 1]))
            zr = (1 - t) * ring[0, 2] + t * ring[12, 2]
            p[2] = cz - (cz - zr) * min(ex, 1.0) ** 2
            grid[i][j] = C.add([p])[0]
    for i in range(3):
        for j in range(6):
            C.f.append((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))
    cap = ids[-1] + [i for g in grid for i in g if i not in top]
    # legs: half ring 0 and three points under the crotch make the first ring of sixteen
    m = C.add([(0, y, z) for y, z in S["crotch"]])
    prev = ids[0] + m[::-1]
    ang = np.radians((np.arange(16) - 6) * 22.5)
    for ox, oz, ix, iz, yf, yb, yc, n in S["leg"]:
        o, i = np.array([ox, yc, oz]), np.array([ix, yc, iz])
        c, h = (o + i) / 2, (o - i) / 2
        cur = C.add([c + h * _body_pow(_m.cos(a), n) + np.array([0, (yb - yc if _m.sin(a) > 0 else yc - yf) * _body_pow(_m.sin(a), n), 0]) for a in ang])
        C.strip(prev, cur, flip=True)
        prev = cur
    # the foot
    fs = S["foot"]
    fd = np.array([_m.sin(_m.radians(9)), -_m.cos(_m.radians(9)), 0.0])
    sd = np.array([-fd[1], fd[0], 0.0])                                   # to the outside
    org = np.array([S["ankle"][0], S["ankle"][1], 0.0])
    up = np.array([0, 0, 1.0])
    for tf, tz, bf, bz, w, n, slant, arch in _BODY_FOOT:
        t, b = org + (fd * tf + up * tz) * fs, org + (fd * bf + up * bz) * fs
        c, h = (t + b) / 2, (t - b) / 2                                   # h points to the dorsum (angle -90)
        pts = []
        for a in ang:
            q = _body_pow(_m.cos(a), n)                                       # -1 inside .. 1 outside
            x = c - h * _body_pow(_m.sin(a), n) + (sd - fd * slant) * w * fs * q
            x[2] = x[2] * (1 - .12 * q * (tz < 7)) + arch * fs * max(-q, 0) * max(_m.sin(a), 0) ** .5
            pts.append(x)
        cur = C.add(pts)
        C.strip(prev, cur, flip=True)
        prev = cur
    # toes: five over three quads close the last ring; 0..5 dorsum, 5..8 outside, 8..13 sole, 13..16 inside
    edge = []                                                              # the six lines dorsum -> sole between the toes
    lines = [[prev[0], prev[15], prev[14], prev[13]]] + [None] * 4 + [[prev[5], prev[6], prev[7], prev[8]]]
    for k in range(6):
        ta, tb = _BODY_TOES[max(k - 1, 0)], _BODY_TOES[min(k, 4)]
        f = (ta[0] + tb[0]) / 2 + (0.35 if 0 < k < 5 else 0)
        s = (ta[1] + ta[3] + tb[1] - tb[3]) / 2 if 0 < k < 5 else (tb[1] - tb[3] if k == 0 else ta[1] + ta[3])
        hgt = (ta[4] + tb[4]) / 2 * (.98 if 0 < k < 5 else .8)
        edge.append([org + (fd * f + sd * s + up * z) * fs for z in (hgt, hgt * .68, hgt * .34, .15)])
    first = [C.add(e) for e in edge]
    loop = [first[k][0] for k in range(6)] + first[5][1:3] + [first[k][3] for k in range(5, -1, -1)] + first[0][2:0:-1]
    C.strip(prev, loop, flip=True)
    for k in range(5):
        f0, s0, ln, hw, hg = _BODY_TOES[k]
        a, b = first[k], first[k + 1]
        base = [a[0], b[0], b[1], b[2], b[3], a[3], a[2], a[1]]
        turn = -.02 * (k - 1.0)
        rg = []
        for q, kw, kh in ((.30, .98, .93), (.62, .98, .80), (.88, .74, .56)):
            c = org + (fd * (f0 + ln * q) + sd * (s0 + turn * ln * q) + up * (hg * kh / 2 + .02)) * fs
            rg.append(_body_oct(c, up * fs, sd * fs, hg * kh / 2, hw * kw, 2.3))
        C.digit(base, rg, None, flip=True)
    # arms: fourteen points round the armhole, over the shoulder first, front to back
    if arms:
        prev = ids[13][4:9] + [ids[12][8], ids[11][8]] + ids[10][8:3:-1] + [ids[11][4], ids[12][4]]
        hole, root = prev, []
        ang = np.radians((np.arange(14) - 2) * 360.0 / 14)
        joints = []
        for ox, oz, ix, iz, yf, yb, yc, n in S["arm"]:
            o, i = np.array([ox, yc, oz]), np.array([ix, yc, iz])
            c, h = (o + i) / 2, (o - i) / 2
            cur = C.add([c + h * _body_pow(_m.cos(a), n) + np.array([0, (yb - yc if _m.sin(a) > 0 else yc - yf) * _body_pow(_m.sin(a), n), 0]) for a in ang])
            C.strip(prev, cur, flip=True)
            prev = cur
            joints.append(c)
            root += cur if len(joints) < 3 else []
        L["elbow_r"] = (joints[6] + joints[7]) / 2
        hs = S["hand"]
        wr = c
        out = h / np.linalg.norm(h)                                       # back of the hand
        ev = np.array([0.0, 1.0, 0.0])                                    # across, thumb side negative
        ax = np.array([out[2], 0, -out[0]])
        ax = _unit(ax + np.array([0, -.05, 0]))
        ev = _unit(ev - ax * (ev @ ax))
        L["wrist_r"] = wr
        L["hand_along_r"], L["hand_back_r"] = wr + ax * hs, wr + out * hs     # the hand's own axes and size, as points
        rings = []
        for t, th, yf, yb, n in ((2.3, 1.7, -3.0, 2.8, 2.3), (5.4, 1.6, -3.5, 3.35, 2.5), (7.8, 1.35, -3.7, 3.5, 2.6)):
            c = wr + ax * t * hs
            r = [c + out * th * hs * _body_pow(_m.cos(a), n) + ev * hs * (yb if _m.sin(a) > 0 else -yf) * _body_pow(_m.sin(a), n) for a in ang]
            rings.append(C.add(r))
        C.strip(prev, rings[0], flip=True)
        # the thumb leaves the front side (11..14 of the ring) between the first two palm rings
        a, b = rings[0], rings[1]
        for i in range(14):
            if i not in (11, 12, 13):
                j = (i + 1) % 14
                C.f.append((b[i], b[j], a[j], a[i]))
        base = [a[0], b[0], b[13], b[12], b[11], a[11], a[12], a[13]]
        tb = wr + (ax * 3.2 + ev * -2.6 + out * -.5) * hs
        rg = []
        d = _unit(ax * .60 - ev * .77 - out * .28)
        across = _unit(ax - d * (ax @ d))
        nail = np.cross(across, d)
        nail = nail if nail @ out > 0 else -nail
        pos = tb + d * 2.3 * hs
        for q, r0, r1 in ((0, 1.1, 1.15), (1.6, .95, .98), (3.0, .92, .98), (4.3, .76, .86), (5.2, .42, .5)):
            rg.append(_body_oct(pos + d * q * hs, nail * hs, across * hs, r0, r1))
        C.digit(base, rg, None, flip=True)
        C.strip(rings[1], rings[2], flip=True)
        # the four fingers close the palm: lines back -> palm between them
        prev = rings[2]
        first = []
        for k in range(5):
            fa, fb = _BODY_FINGERS[max(k - 1, 0)], _BODY_FINGERS[min(k, 3)]
            t = (fa[0] + fb[0]) / 2 + (.45 if 0 < k < 4 else 0)
            y = (fa[1] + fb[1]) / 2 if 0 < k < 4 else (fb[1] - fb[3] * .84 if k == 0 else fa[1] + fa[3] * .84)
            first.append(C.add([wr + (ax * t + ev * y + out * z) * hs for z in ((.60, .2, -.35, -.80) if 0 < k < 4 else (.60, .26, -.28, -.62))]))
        loop = [first[k][0] for k in range(5)] + first[4][1:3] + [first[k][3] for k in range(4, -1, -1)] + first[0][2:0:-1]
        C.strip(prev, loop, flip=True)
        for k in range(4):
            t0, y0, ln, r = _BODY_FINGERS[k]
            a, b = first[k], first[k + 1]
            base = [a[0], b[0], b[1], b[2], b[3], a[3], a[2], a[1]]
            pos, rg, fan = wr + (ax * t0 + ev * y0) * hs, [], .035 * (k - 1.2)
            at = 0.0
            for q, bend, kr in ((.17, 8, 1.0), (.42, 14, .96), (.55, 28, .95), (.76, 38, .87), (.91, 44, .74), (1.0, 46, .42)):
                d = _unit(ax * _m.cos(_m.radians(bend)) - out * _m.sin(_m.radians(bend)) + ev * fan)
                pos = pos + d * (q - at) * ln * hs
                at = q
                u = _unit(out - d * (out @ d))
                rg.append(_body_oct(pos, u * hs, np.cross(d, u) * hs * (1 if np.cross(d, u) @ ev > 0 else -1), r * kr, r * kr))
            C.digit(base, rg, None, flip=True)
            if k == 1:
                L["hand_tip_r"] = pos
    # fair the joins, where rings drafted apart meet: the crotch and seat, the armhole, the toes and the knuckles
    v = np.array(C.v)
    f = np.array(C.f)
    soft = np.zeros(len(v))
    soft[m] = .3
    soft[[ids[0][j] for j in (0, 1, 11, 12)]] = .2, .1, .15, .2
    soft[cap] = .15
    if arms:
        soft[[ids[r][j] for r in (10, 11, 12, 13) for j in (3, 9)] + ids[14][4:9]] = .2
        soft[hole] = .55
        soft[root] = .4
        soft[rings[2] + [i for e in first for i in e]] = .3
    _body_fair(v, f, soft, 3)
    mid = np.abs(v[:, 0]) < 1e-9
    n = len(v)
    other = np.arange(n) + n
    other[mid] = np.nonzero(mid)[0]
    keep = np.concatenate([np.ones(n, bool), ~mid])
    re = np.cumsum(keep) - 1
    v2 = np.concatenate([v, v * [-1, 1, 1]])[keep]
    f2 = re[np.concatenate([f, other[f][:, ::-1]])]
    used = np.unique(f2)
    re = np.full(len(v2), -1)
    re[used] = np.arange(len(used))
    return v2[used] * .01, re[f2], L


def _body_fair(v, f, w, rounds):
    """Move the points of the half cage towards the mean of their neighbours by the share *w* (x = 0 stays)."""
    mid = np.abs(v[:, 0]) < 1e-9
    e = np.concatenate([f, np.roll(f, -1, 1)], 1).reshape(-1, 2, 4)
    a = np.concatenate([e[:, 0].ravel(), e[:, 1].ravel()])
    b = np.concatenate([e[:, 1].ravel(), e[:, 0].ravel()])
    both = np.concatenate([a, a[mid[a] & ~mid[b]]]), np.concatenate([b, b[mid[a] & ~mid[b]]])
    cnt = np.maximum(np.bincount(both[0], minlength=len(v)), 1)
    for _ in range(rounds):
        for k in range(3):
            mean = np.bincount(both[0], v[both[1], k], len(v)) / cnt
            v[:, k] += w * (mean - v[:, k]) * (~mid if k == 0 else 1)


def _body_limit(nv, F):
    """The Catmull-Clark limit position of every vertex, as a function of the vertex positions."""
    val = np.bincount(F.ravel(), minlength=nv).astype(float)

    def f(V):
        edge, diag = np.zeros_like(V), np.zeros_like(V)
        for k in range(3):
            p = V[:, k][F]
            edge[:, k] = np.bincount(F.ravel(), (np.roll(p, -1, 1) + np.roll(p, 1, 1)).ravel() / 2, nv)
            diag[:, k] = np.bincount(F.ravel(), np.roll(p, 2, 1).ravel(), nv)
        w = val[:, None]
        return (w * w * V + 4 * edge + diag) / (w * (w + 5))
    return f


def _body_subdivide(V, F):
    """One Catmull-Clark step of a closed quad mesh."""
    nv, nf = len(V), len(F)
    a, b = F.ravel(), np.roll(F, -1, 1).ravel()
    key = np.minimum(a, b) * nv + np.maximum(a, b)
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    ne = len(first)
    fp = V[F].mean(1)
    mid = (V[a[first]] + V[b[first]]) / 2
    fi = np.repeat(np.arange(nf), 4)
    val = np.bincount(a, minlength=nv).astype(float)[:, None]
    ep, fa, em = np.zeros((ne, 3)), np.zeros((nv, 3)), np.zeros((nv, 3))
    for k in range(3):
        ep[:, k] = np.bincount(inv, fp[fi, k], ne) / 4 + mid[:, k] / 2
        fa[:, k] = np.bincount(a, fp[fi, k], nv)
        em[:, k] = np.bincount(a, mid[inv, k] + mid[np.roll(inv.reshape(-1, 4), 1, 1).ravel(), k], nv) / 2
    vp = (fa / val + 2 * em / val + (val - 3) * V) / val
    e = inv.reshape(-1, 4) + nv
    c = np.arange(nf) + nv + ne
    Q = np.stack([F, e, np.repeat(c[:, None], 4, 1), np.roll(e, 1, 1)], axis=2).reshape(-1, 4)
    return np.concatenate([vp, ep, fp]), Q


def _body_skin(V, F, budget=0, fit=8):
    """The smooth surface through the cage points: solve for the control points, subdivide once and go to the
    limit surface. With a *budget* of triangles the quads that are bent the most are split once more (their
    points are on the same limit surface; a neighbour that is not split takes the point on the shared edge)."""
    lim = _body_limit(len(V), F)
    P = V.copy()
    for _ in range(fit):
        P += V - lim(P)
    P1, F1 = _body_subdivide(P, F)
    V1 = _body_limit(len(P1), F1)(P1)
    if not budget:
        return V1, np.concatenate([F1[:, [0, 1, 2]], F1[:, [0, 2, 3]]])
    P2, F2 = _body_subdivide(P1, F1)
    V2 = _body_limit(len(P2), F2)(P2)                                       # points of P1, then edges, then faces
    F2 = F2.reshape(-1, 4, 4)                                             # quad, corner, (corner, edge, centre, edge before)
    E, M = F2[:, :, 1], F2[:, 0, 2]
    sag = np.linalg.norm(V2[E] - (V2[F1] + V2[np.roll(F1, -1, 1)]) / 2, axis=2).max(1)
    sag = np.maximum(sag, np.linalg.norm(V2[M] - V2[F1].mean(1), axis=1))
    size = np.linalg.norm(V2[F1[:, 2]] - V2[F1[:, 0]], axis=1)
    size = size * (1 + 2 * (V1[F1[:, 0], 2] > 0.8 * V1[:, 2].max()))          # the head and shoulders are seen closest
    size = np.where(sag > .03 * size, 6 * size, size)                     # tips of fingers and toes
    order = np.argsort(-np.round(sag * size, 9), kind="stable")   # large bent quads first; mirror pairs stay together
    split = np.zeros(len(F1), bool)
    for share in (7.0, 7.5, 8.0, 8.5, 9.0, 10.0, 12.0):                   # each split quad costs six triangles, its neighbours some more
        split[:] = False
        split[order[:max(0, int((budget - 2 * len(F1)) / share))]] = True
        on = np.zeros(len(V2), bool)
        on[E[split]] = True
        fans = ~split & on[E].any(1)
        if 8 * split.sum() + 2 * (~split & ~fans).sum() + (4 + on[E[fans]].sum(1)).sum() <= budget:
            break
    T = [np.concatenate([F2[split].reshape(-1, 4)[:, [0, 1, 2]], F2[split].reshape(-1, 4)[:, [0, 2, 3]]])]
    k = on[E]
    plain = ~split & ~k.any(1)
    T += [F1[plain][:, [0, 1, 2]], F1[plain][:, [0, 2, 3]]]
    fan = np.nonzero(~split & k.any(1))[0]                                # a fan round the centre point
    for c in range(4):
        q, h = fan[k[fan, c]], fan[~k[fan, c]]
        a, b = F1[:, c], F1[:, (c + 1) % 4]
        T += [np.stack([a[q], E[q, c], M[q]], 1), np.stack([E[q, c], b[q], M[q]], 1), np.stack([a[h], b[h], M[h]], 1)]
    T = np.concatenate(T)
    used, T = np.unique(T, return_inverse=True)
    return V2[used], T.reshape(-1, 3)


def _smooth_normals(verts, tris, iters=12):
    """Vertex normals of a triangle mesh, averaged over a neighbourhood a few centimetres wide, so that a
    garment lifted along them keeps its distance over ridges and does not fold in hollows."""
    fn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    deg = np.bincount(e.ravel(), minlength=len(verts)).astype(float) + 1.0
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    for _ in range(iters):
        acc = vn.copy()
        np.add.at(acc, e[:, 0], vn[e[:, 1]])
        np.add.at(acc, e[:, 1], vn[e[:, 0]])
        vn = acc / deg[:, None]
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    return vn


def _make_mesh(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    faces = [tuple(map(int, f)) for f in faces]
    # The edges are given, in order: Blender would list them in an order that changes with its number of threads.
    edges = sorted({(min(a, b), max(a, b)) for f in faces for a, b in zip(f, f[1:] + f[:1])})
    mesh.from_pydata([tuple(map(float, v)) for v in verts], edges, faces)
    mesh.update()
    return mesh


def _loops(verts, tris, z):
    """The closed polylines (list of (n, 3) arrays) where the plane height z cuts the triangles."""
    zv = verts[:, 2] - z
    f = tris
    d = zv[f]
    neg = d < 0.0
    cut = (neg.sum(axis=1) == 1) | (neg.sum(axis=1) == 2)
    f, d = f[cut], d[cut]
    pts, adj = [], {}
    key = {}
    segs = []
    for tri, dv in zip(f, d):
        ends = []
        for i in range(3):
            a, b = tri[i], tri[(i + 1) % 3]
            da, db = dv[i], dv[(i + 1) % 3]
            if (da < 0) != (db < 0):
                ek = (min(a, b), max(a, b))
                if ek not in key:
                    t = da / (da - db)
                    key[ek] = len(pts)
                    pts.append(verts[a] + t * (verts[b] - verts[a]))
                ends.append(key[ek])
        if len(ends) == 2:
            segs.append(ends)
    for a, b in segs:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen, out = set(), []
    pts = np.array(pts)
    for s in adj:
        if s in seen:
            continue
        loop, cur, prev = [s], s, -1
        seen.add(s)
        while True:
            nxt = [q for q in adj[cur] if q != prev and q not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            seen.add(cur)
            loop.append(cur)
        out.append(pts[loop])
    return out


def _area_centroid(loop):
    """Centroid of the area inside a closed polyline (steady where the mean of its points is not)."""
    x, y = loop[:, 0], loop[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    area = cr.sum() * 0.5
    if abs(area) < 1e-12:
        return loop[:, :2].mean(axis=0)
    return np.array([((x + x1) * cr).sum(), ((y + y1) * cr).sum()]) / (6.0 * area)


def _hull(p):
    """Convex hull of the (n, 2+) points, counter-clockwise, as a list of (x, y)."""
    p = sorted(map(tuple, np.asarray(p)[:, :2]))

    def half(points):
        h = []
        for q in points:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h
    return half(p)[:-1] + half(p[::-1])[:-1]


def _hull_ring(p):
    """The convex outline of points *p* as an (n, 3) array at their height."""
    h = np.array(_hull(p), float)
    return np.column_stack([h[:, :2], np.full(len(h), float(np.mean(p[:, 2])))])


def _hull_perimeter(p):
    hull = _hull(p)
    return sum(_m.dist(hull[i], hull[(i + 1) % len(hull)]) for i in range(len(hull)))


def _clip(verts, tris, f, vdata):
    """Keep the part of the triangle mesh where the scalar field f (one value per vertex) is <= 0, cutting the
    triangles that cross f = 0 exactly (linear along an edge), so the cut edge is a clean curve.
    *vdata* (n, k) rides along. Returns (verts, tris, vdata)."""
    inside = f <= 0.0
    tris = tris[(f[tris] < 0.0).any(axis=1)]                      # one that only touches the cut from outside is off
    ni = inside[tris].sum(axis=1)
    out_v, out_d, cache = [verts], [vdata], {}
    new_v, new_d = [], []
    base = len(verts)

    def cut(a, b):
        if f[a] == 0.0:                                  # the cut goes through this very point
            return a
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            t = f[a] / (f[a] - f[b])                 # f changes sign between a (inside) and b (outside) or back
            cache[key] = base + len(new_v)
            new_v.append(verts[a] + t * (verts[b] - verts[a]))
            new_d.append(vdata[a] + t * (vdata[b] - vdata[a]))
        return cache[key]

    faces = [tris[ni == 3]]
    one, two = [], []
    for tri in tris[ni == 1]:
        k = int(np.argmax(inside[tri]))
        a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]      # a inside, keeping the winding
        one.append((a, cut(a, b), cut(a, c)))
    for tri in tris[ni == 2]:
        k = int(np.argmin(inside[tri]))
        a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]      # a outside, b and c inside
        ab, ac = cut(b, a), cut(c, a)
        two += [t for t in ((b, c, ac), (b, ac, ab)) if len(set(t)) == 3]
    faces += [np.array(one, int).reshape(-1, 3), np.array(two, int).reshape(-1, 3)]
    verts2 = np.concatenate([verts] + ([np.array(new_v)] if new_v else []))
    data2 = np.concatenate([vdata] + ([np.array(new_d)] if new_d else []))
    tris2 = np.concatenate(faces)
    used = np.unique(tris2)
    remap = np.full(len(verts2), -1)
    remap[used] = np.arange(len(used))
    return verts2[used], remap[tris2], data2[used]


def _refine(verts, tris, vdata, fn, band, rounds=2):
    """Split the triangles that cross or come near the cut f = 0 (|f| < band at a vertex), edge by edge, so that the cut
    follows a thin strap or a curve instead of the coarse mesh. New vertices are midpoints; vdata rides along."""
    for _ in range(rounds):
        f = fn(verts)
        near = np.abs(f) < band
        e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        e = np.sort(e, axis=1)
        mark = near[e[:, 0]] | near[e[:, 1]] | ((f[e[:, 0]] <= 0.0) != (f[e[:, 1]] <= 0.0))       # near the cut, or across it
        ue, inv = np.unique(e[mark], axis=0, return_inverse=True)
        if not len(ue):
            break
        mid = {(int(a), int(b)): len(verts) + i for i, (a, b) in enumerate(ue)}
        verts = np.concatenate([verts, (verts[ue[:, 0]] + verts[ue[:, 1]]) * 0.5])
        vdata = np.concatenate([vdata, (vdata[ue[:, 0]] + vdata[ue[:, 1]]) * 0.5])
        out = []
        for a, b, c in tris:
            m = [mid.get((min(a, b), max(a, b))), mid.get((min(b, c), max(b, c))), mid.get((min(c, a), max(c, a)))]
            k = sum(x is not None for x in m)
            if k == 0:
                out.append((a, b, c))
            elif k == 3:
                out += [(a, m[0], m[2]), (m[0], b, m[1]), (m[2], m[1], c), (m[0], m[1], m[2])]
            elif k == 1:
                i = [x is not None for x in m].index(True)
                p = (a, b, c)
                v0, v1, v2 = p[i], p[(i + 1) % 3], p[(i + 2) % 3]
                out += [(v0, m[i], v2), (m[i], v1, v2)]
            else:
                i = [x is None for x in m].index(True)      # the one unmarked edge
                p, q = (a, b, c), m
                v0, v1, v2 = p[i], p[(i + 1) % 3], p[(i + 2) % 3]
                # edge i joins v0-v1 (unmarked); edges i+1 (v1-v2) and i+2 (v2-v0) are split
                s1, s2 = q[(i + 1) % 3], q[(i + 2) % 3]
                out += [(v0, v1, s1), (v0, s1, s2), (s2, s1, v2)]
        tris = np.array(out, dtype=np.int64)
    return verts, tris, vdata


def _seg_dist(p, a, b):
    """(distance of the points p (n, 3) to the segment a-b, parameter along it in metres)."""
    ab = np.asarray(b, float) - np.asarray(a, float)
    ln = float(np.linalg.norm(ab))
    t = np.clip((p - a) @ ab / ln, 0.0, ln)
    return np.linalg.norm(p - (np.asarray(a) + t[:, None] * ab / ln), axis=1), (p - a) @ ab / ln


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# style: (bottom height rule, sleeve length or None, strap half-width, strap x, front dip, neck radius)
_UNDER = {
    "camisole": dict(sleeve=None, strap=(0.0090, 0.088), dip=-0.030, up=0.070, who="female"),
    "tank": dict(sleeve=None, strap=(0.0170, 0.094), dip=-0.010, up=0.060, who="female"),
    "tee": dict(sleeve=0.095, strap=None, dip=0.030, who="male"),
    "undershirt": dict(sleeve=None, strap=(0.0220, 0.106), dip=0.025, up=0.030, who="male"),
    "briefs": dict(lower=True, leg=-0.05, rise=0.065),
    "boxers": dict(lower=True, leg=-0.13, rise=0.065),
}


# the top of the hollow between arm and chest (x, z)
# the poses of ``Body.pose``. arms: for the right and the left one, the degrees down, back, and the bend of the elbow;
# stance: the tilt of the hips; over: how far they go to the carrying ankle, as a share of the way; ahead: and forward (m);
# yaw: their turn to the free side; feet: the degrees the carrying and the free foot turn out; step: how far the free one
# goes out and back (m); male: what is other for him; head: its turn to the free side; roll: the turn of the forearms
_POSES = {"relaxed": {"arms": ((14.5, 4.0, 20.0), (13.0, 2.0, 15.0)), "stance": 4.0},
          "stand": {"arms": ((18.0, 3.0, 13.0), (16.5, 1.0, 18.0)), "stance": 6.6, "over": 0.58, "ahead": 0.055, "yaw": 4.0,
                    "feet": (5.0, 19.0), "step": (-0.009, -0.19), "head": 8.0, "roll": 36.0,
                    "male": {"arms": ((20.5, 3.0, 17.5), (19.5, 1.0, 22.5)), "stance": 4.5, "ahead": 0.041, "feet": (5.0, 15.0),
                             "step": (-0.009, -0.14)}}}
_STAND = {"step": ((-0.03, -0.19), (0.03, -0.02)), "ahead": (0.0, 0.055), "over": (0.3, 0.6), "yaw": (0.0, 5.0)}      # what pose() takes
_BODY_ARMPIT = {"female": (0.152, 1.259), "male": (0.179, 1.345)}


def _curves(data):
    """The animation curves of a data-block, in the action layout of any Blender version."""
    action, slot = data.animation_data.action, getattr(data.animation_data, "action_slot", None)
    if slot is None:
        return list(action.fcurves)
    return [c for layer in action.layers for strip in layer.strips for bag in strip.channelbags if bag.slot == slot for c in bag.fcurves]


class Body:
    """A figure: ``obj`` (the Blender object), ``landmarks``, and the measuring helpers.

    ``bvh`` is the whole figure; ``core`` is the trunk, neck, head and legs without the arms (a
    second, coarser surface of the same cage), which is what a garment is wrapped on: a ray from the
    body axis meets the trunk even where the arm hangs next to it."""

    def __init__(self, obj, verts, tris, core_verts, core_tris, landmarks, kind, height):
        self.core_normals = _smooth_normals(np.asarray(core_verts), np.asarray(core_tris))
        self.obj, self.verts, self.tris, self.landmarks, self.kind, self.height = obj, verts, tris, landmarks, kind, height
        self.core_verts, self.core_tris = core_verts, core_tris
        self.bvh = BVHTree.FromPolygons([tuple(map(float, v)) for v in verts], [tuple(map(int, t)) for t in tris])
        self.core = BVHTree.FromPolygons([tuple(map(float, v)) for v in core_verts], [tuple(map(int, t)) for t in core_tris])
        self._slices = {}
        self.cut_on = verts                                                # the points the underlayers are cut from
        self.worn = []                                                     # the static clothes, for pose()
        self.end_frame = 0                                                 # the last frame of its motion, 0 for a still figure

    def underlayer(self, style=None, bottom=None, offset=0.0025, tone="white", name="Underlayer", collection=None, max_tris=12000):
        """A plain fitted garment cut from the body surface and lifted *offset* (2.5 mm) along its smoothed normals:
        a static, open shell (a helper that is worn under the real garments, not simulated), tagged
        ``obj["ppf_static"] = True``. ``style``: female "camisole" (straps, scoop neck, ends just over the waist) and
        "tank" (to the hip); male "tee" (short sleeves, crew neck) and "undershirt" (sleeveless). The default style is the
        figure's own (camisole or tee). *bottom* is the hem height in metres (its default is per style); the lower
        garment's top edge belongs at least 2 cm below it, or its waistband over the hem. ``self.underlayer_bottom_z``
        is the hem height of the last one made; the object is ``self.underlayer_obj``."""
        style = style or ("camisole" if self.kind == "female" else "tee")
        spec = _UNDER[style]
        L = self.landmarks
        lower = bool(spec.get("lower"))
        if lower:
            top_z = L["hip_z"] + spec["rise"] if bottom is None else bottom       # *bottom* is the waistband height here
            bottom = L["crotch_z"] + spec["leg"]
        elif bottom is None:
            bottom = {"camisole": L["waist_z"] + 0.03, "tank": L["hip_z"] + 0.04, "tee": L["hip_z"] + 0.05,
                      "undershirt": L["hip_z"] + 0.05}[style]
        # a lighter copy of the figure to cut from
        me = self.obj.data.copy()
        tmp = bpy.data.objects.new("_under_src", me)
        bpy.context.scene.collection.objects.link(tmp)
        if me.shape_keys:                                    # after pose(): the figure as built, whatever the timeline shows
            tmp.shape_key_clear()
        me.vertices.foreach_set("co", self.cut_on.astype(np.float32).ravel())
        mod = tmp.modifiers.new("d", "DECIMATE")
        mod.ratio = 0.4
        mod.use_collapse_triangulate = True
        dec = bpy.data.meshes.new_from_object(tmp.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        bpy.data.objects.remove(tmp)
        n = len(dec.vertices)
        v = np.empty(n * 3)
        dec.vertices.foreach_get("co", v)
        v = v.reshape(-1, 3)
        t = np.empty(len(dec.polygons) * 3, dtype=np.int64)
        dec.polygons.foreach_get("vertices", t)
        t = t.reshape(-1, 3)
        bpy.data.meshes.remove(dec)
        nrm = _smooth_normals(v, t, iters=4)
        S, E, W, H = (np.asarray(L[k], float) for k in ("shoulder_r", "elbow_r", "wrist_r", "hand_tip_r"))
        sc = self.height / BODY_SPECS[self.kind]["height"]
        az = L["armpit_z"]
        x_u = max(float(np.abs(l[:, 0]).max()) for l in self.loops(az - 0.03)) + 0.006
        dirE = (E - S) / np.linalg.norm(E - S)

        def field(Q):
            ax, y, z = np.abs(Q[:, 0]), Q[:, 1], Q[:, 2]
            P = np.column_stack([ax, y, z])
            d_u, t_u = _seg_dist(P, S - dirE * 0.03, E)
            d_f, _ = _seg_dist(P, E, W)
            d_h, _ = _seg_dist(P, W, H)
            if lower:                                           # trunks: a waistband, the seat, the legs down to the hem
                hem = bottom + 0.012 * sc * (1.0 - _smoothstep((ax - 0.04) / 0.08)) * 0.0
                return np.maximum.reduce([hem - z, z - top_z, ax - 0.215 * sc, 0.056 * sc + 0.02 - d_u, 0.042 * sc + 0.03 - d_f, 0.05 * sc + 0.03 - d_h])
            w = _smoothstep((-y + 0.012) / 0.05)               # 1 on the front, 0 on the back
            if spec["strap"]:
                sh, sx = spec["strap"][0] * sc, spec["strap"][1] * sc
                zf = az - spec["dip"] * sc + (spec["dip"] + spec["up"]) * sc * _smoothstep(ax / sx)
                zb = az + 0.060 * sc + 0.012 * sc * _smoothstep(ax / sx)
                top = w * zf + (1.0 - w) * zb
                xe = sx + sh
                zt = az + spec["up"] * sc
                u = np.clip((z - (az - 0.025)) / (zt + 0.03 - (az - 0.025)), 0.0, 1.0)
                ax_b = xe + (x_u - xe) * (1.0 - u) ** 2 + 6.0 * np.maximum(az - 0.025 - z, 0.0)   # no step at the armpit
                f_main = np.maximum.reduce([bottom - z, z - top, ax - ax_b])
                f_strap = np.maximum.reduce([np.abs(ax - sx) - sh, z - (L["neck_base_z"] + 0.03 * sc), top - 0.035 * sc - z])
                f = np.minimum(f_main, f_strap)
                arm = (0.056 if self.kind == "female" else 0.066) * sc + 0.012 - d_u
                f = np.maximum(f, arm) + 0.006 * np.maximum(1.0 - np.abs(f - arm) / 0.024, 0.0) ** 2      # a rounded corner at the armpit
                return np.maximum.reduce([f, 0.042 * sc + 0.02 - d_f, 0.05 * sc + 0.02 - d_h])
            rx = (0.066 if self.kind == "female" else 0.080) * sc
            z0 = L["neck_base_z"] + 0.01 * sc
            rz = (0.050 * w + 0.016 * (1.0 - w)) * sc
            if spec.get("long"):                                # a shirt: the neckline under a collar, and sleeves to 4.5 cm above the wrist
                z0, rx = L["neck_base_z"] + 0.030 * sc, 0.110 * sc
                rz = (0.020 * w + 0.003 * (1.0 - w)) * sc
            curve = z0 - rz * np.sqrt(np.maximum(1.0 - (ax / rx) ** 2, 0.0))      # a round crew neck, lower in front
            f_neck = np.where(ax < rx, z - curve, -1.0)
            f_main = np.maximum.reduce([bottom - z, z - z0])
            if spec.get("long"):
                d_l, _ = _seg_dist(P, E, H)
                _, t_f = _seg_dist(P, E, W)
                f_arm = np.minimum(t_f - (np.linalg.norm(W - E) - 0.045 * sc), 0.10 * sc - d_l)
                return np.maximum.reduce([np.where(ax < 0.30 * sc, bottom - z, -1.0), z - z0, f_neck, f_arm])
            f_arm = np.minimum(t_u - spec["sleeve"] * sc, 0.05 * sc + 0.05 - d_u)   # an arm point stays inside the sleeve length
            return np.maximum.reduce([f_main, f_neck, f_arm, 0.042 * sc + 0.03 - d_f, 0.05 * sc + 0.03 - d_h])

        vd = np.concatenate([nrm, np.zeros((len(v), 0))], axis=1)
        v, t, vd = _refine(v, t, vd, field, 0.009, rounds=2)
        f = field(v)
        cv, ct, cd = _clip(v, t, f, vd)
        nn = cd[:, :3] / np.maximum(np.linalg.norm(cd[:, :3], axis=1, keepdims=True), 1e-12)
        cv = cv + nn * offset
        mesh = _make_mesh(name, cv, ct)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(mesh)
        bm.free()
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        (collection or bpy.context.scene.collection).objects.link(obj)
        self.worn.append(obj)
        obj["ppf_static"] = True
        obj["underlayer_style"] = style
        if style != "_tee":
            self._split_long(mesh, 9.0)                                    # only takes the slivers out
        mesh.materials.append(trimming(name, "jersey", None if tone == "white" else (0.24, 0.24, 0.245)))
        if lower:
            self.underlayer_top_z, self.underlayer_lower_obj = float(top_z), obj
        else:
            self.underlayer_bottom_z, self.underlayer_obj = float(bottom), obj
        return obj

    def _garment(self, verts, faces, rgb, name, rough=None, kind="jersey", rim=0.0025, even=8, collection=None):
        """A static shell worn under the simulated garments, from its outer surface: every open edge is turned in by
        *rim*, so a hem shows a thickness. *even*: how often the ragged edge of a cut is evened out."""
        mesh = _make_mesh(name, np.asarray(verts, float), faces)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        rims = dict.fromkeys(q for e in bm.edges if e.is_boundary for q in e.verts)      # in order, so every build is the same
        if even:
            bmesh.ops.remove_doubles(bm, verts=list(rims), dist=0.003)
            bmesh.ops.dissolve_degenerate(bm, edges=bm.edges[:], dist=0.0005)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > (3 if even else 4)])
        once = set()                                        # where a cut's slivers fold up, two triangles lie on each other
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if frozenset(f.verts) in once or once.add(frozenset(f.verts))] if even else [], context="FACES")
        bm.normal_update()
        edge = [e for e in bm.edges if e.is_boundary] if even else []        # not *even*: a finished piece made again
        inward = {q: q.normal.copy() for e in edge for q in e.verts}
        surface = BVHTree.FromBMesh(bm) if edge else None
        beside = {q: [e.other_vert(q) for e in q.link_edges if e.is_boundary] for q in inward}
        for _ in range(3 * even if rim else even):       # a shell that is worked on further keeps its rows
            place = {q: q.co * 0.5 + sum((p.co for p in b), Vector()) * (0.5 / len(b)) for q, b in beside.items()}
            inward = {q: (inward[q] + sum((inward[p] for p in b), Vector())).normalized() for q, b in beside.items()}
            for q, p in place.items():
                q.co = surface.find_nearest(p)[0] if rim else p     # rounder along the cloth, not into the figure
        if edge:                                            # the slivers a cut leaves would crease the edge
            strip = dict.fromkeys(f for q in inward for f in q.link_faces if len(f.verts) == 3)
            bmesh.ops.beautify_fill(bm, faces=list(strip), edges=list(dict.fromkeys(e for f in strip for e in f.edges if len(e.link_faces) == 2 and all(g in strip for g in e.link_faces))))
            edge = [e for e in bm.edges if e.is_boundary]
            # and the rows behind the edge give way with it: evened out along the cloth, on its own surface
            near, row = dict.fromkeys(inward, 0), list(inward)
            for k in range(1, 5 if rim else 1):
                row = list(dict.fromkeys(p for q in row for p in (e.other_vert(q) for e in q.link_edges) if p not in near))
                near.update(dict.fromkeys(row, k))
            inner = [q for q, k in near.items() if k]
            for turn in range(24 if rim else 0):
                place = {q: q.co * 0.5 + sum((e.other_vert(q).co for e in q.link_edges), Vector()) * (0.5 / len(q.link_edges)) for q in inner}
                for q, p in place.items():
                    q.co = surface.find_nearest(p)[0]
                if turn % 6 == 5:
                    strip = dict.fromkeys(f for q in near for f in q.link_faces if len(f.verts) == 3)
                    bmesh.ops.beautify_fill(bm, faces=list(strip), edges=list(dict.fromkeys(e for f in strip for e in f.edges if len(e.link_faces) == 2 and all(g in strip for g in e.link_faces))))
        for e in edge:
            e.smooth = not rim                              # a pressed fold: the light breaks there
        for q in [g for g in (bmesh.ops.extrude_edge_only(bm, edges=edge)["geom"] if edge and rim else []) if isinstance(g, bmesh.types.BMVert)]:
            old = min((e.other_vert(q) for e in q.link_edges if e.other_vert(q) in inward), key=lambda p: (p.co - q.co).length)
            q.co -= inward[old] * rim
        bm.verts.index_update()                             # Blender's fills give the same faces in another order each time
        many = len(bm.verts)
        for part in (bm.edges, bm.faces):
            part.sort(key=lambda g: sum(i * many ** k for k, i in enumerate(sorted(q.index for q in g.verts)[:3])))
        bm.to_mesh(mesh)
        ends = np.empty(2 * len(mesh.edges), np.int32)          # nor do they always start an edge at the same end
        mesh.edges.foreach_get("vertices", ends)
        mesh.edges.foreach_set("vertices", np.sort(ends.reshape(-1, 2), axis=1).ravel())
        bm.free()
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        (collection or bpy.context.scene.collection).objects.link(obj)
        self.worn.append(obj)
        obj["ppf_static"] = True
        if rough is None:
            mesh.materials.append(trimming(name, kind, rgb))
        else:                                               # a plain colour with this roughness
            mat = bpy.data.materials.new(name)
            mat.use_nodes = True
            shader = [nd for nd in mat.node_tree.nodes if nd.type == "BSDF_PRINCIPLED"][0]
            shader.inputs["Base Color"].default_value = (*rgb, 1.0)
            shader.inputs["Roughness"].default_value = rough
            mesh.materials.append(mat)
        return obj

    def _clear(self, verts, gap):
        """*verts* moved out to at least *gap* off the skin."""
        out = np.array(verts, float)
        for i, p in enumerate(out):
            q, n, _, d = self.bvh.find_nearest(Vector(p))
            q, n = np.array(q), np.array(n)
            depth = float((p - q) @ n)
            if d < gap or depth < 0.0:
                out[i] = q + n * gap
        return out

    def tee(self, bottom=None, sleeve=0.150, lift=0.006, hem=0.0, rgb=None, name="Tee", collection=None, sleeve_lift=0.008, rim=0.0025, hang=None):
        """A short-sleeved crew-neck tee that lies on the convex outline of the trunk, so it goes straight over the hollows
        (between the breasts, down the spine), with sleeves that stand off the arm. *bottom* is its hem height (just under
        the waist by default, to be tucked in), *hem* how much further than *lift* it stands off at the hem,
        *sleeve_lift* the same for the sleeves. *hang* (the woman's tee by default): the cloth falls straight from the
        bust to the waist instead of going in under it, and the sleeve rests on the arm and hangs below. *sleeve* None: long sleeves and a shirt's neckline, for ``shirt()``."""
        L = self.landmarks
        bottom = L["waist_z"] - 0.025 if bottom is None else bottom
        _UNDER["_tee"] = dict(sleeve=sleeve, strap=None, dip=0.030, long=sleeve is None)
        raw = self.underlayer("_tee", bottom=bottom, offset=0.0, name="_tee")
        v = np.array([p.co[:] for p in raw.data.vertices])
        t = np.array([tuple(p.vertices) for p in raw.data.polygons])
        old, tint = raw.data, raw.data.materials[0]
        bpy.data.objects.remove(raw)
        bpy.data.meshes.remove(old)
        bpy.data.materials.remove(tint)
        nrm = _smooth_normals(v, t, iters=12)
        S, E = np.asarray(L["shoulder_r"], float), np.asarray(L["elbow_r"], float)
        P = np.column_stack([np.abs(v[:, 0]), v[:, 1], v[:, 2]])
        aside, along = _seg_dist(P, S, E)
        off_core = np.array([self.core.find_nearest(Vector(p))[3] for p in v])
        arm = _smoothstep((off_core - 0.003) / 0.025)
        hang = self.kind == "female" if hang is None else hang
        if hang:                                                # the bust is off the core too, but it is no arm
            arm = arm * (1.0 - _smoothstep((aside - 0.070) / 0.035))
        low = np.clip(1.0 - 1.1 * nrm[:, 2], 0.15, 1.7) if hang else 1.0
        shift = nrm * (lift * (1.0 - 0.6 * arm * hang) + sleeve_lift * low * arm * _smoothstep(along / 0.12))[:, None]
        az = L["armpit_z"]
        if hang:                                                # how far out the cloth is, by angle and height: straight over a hollow
            zs, turns = np.linspace(L["waist_z"] + 0.02, az + 0.12, 44), np.linspace(-_m.pi, _m.pi, 121)
            far = np.zeros((len(zs), len(turns)))
            mid = self.axis_at(0.5 * (zs[0] + az))              # one axis for all heights: straight is straight in space
            for i, z in enumerate(zs):
                q = np.array([self.hull_radial(round(float(z), 3), a, lift)[:2] for a in turns[:-1]]) - np.asarray(mid)[:2]
                a = np.arctan2(q[:, 1], q[:, 0])
                k = np.argsort(a)
                far[i] = np.interp(turns, a[k], np.linalg.norm(q[k], axis=1), period=2.0 * _m.pi)
            for j in range(len(turns)):
                keep = []
                for i in range(len(zs)):
                    while len(keep) > 1 and (far[keep[-1], j] - far[keep[-2], j]) * (zs[i] - zs[keep[-2]]) <= (far[i, j] - far[keep[-2], j]) * (zs[keep[-1]] - zs[keep[-2]]):
                        keep.pop()
                    keep.append(i)
                far[:, j] = np.interp(zs, zs[keep], far[keep, j])
            t_ = np.clip((zs - zs[0]) / (L["bust_z"] - zs[0]), 0.0, 1.0)
            far += (0.010 * 4.0 * t_ * (1.0 - t_))[:, None]     # and a little full above the waist, where it is tucked in
            for _ in range(24):                                 # and round, without the corner over the bust
                far[:, :-1] = 0.5 * far[:, :-1] + 0.25 * (np.roll(far[:, :-1], 1, axis=1) + np.roll(far[:, :-1], -1, axis=1))
                far[:, -1] = far[:, 0]
                far[1:-1] = 0.5 * far[1:-1] + 0.25 * (far[:-2] + far[2:])
        for i, p in enumerate(v):
            w = (1.0 - arm[i]) * (1.0 - _smoothstep((p[2] - az - (0.02 if hang else -0.02)) / 0.09))
            if w > 0.0:
                o = self.axis_at(p[2])
                q = np.asarray(self.hull_radial(round(float(p[2]), 3), _m.atan2(p[1] - o[1], p[0] - o[0]),
                                                lift + hem * _smoothstep((L["waist_z"] - 0.045 - p[2]) / 0.08)))
                if hang and p[2] > zs[0]:
                    a = _m.atan2(p[1] - mid[1], p[0] - mid[0])
                    u, k = np.interp(p[2], zs, np.arange(len(zs))), np.interp(a, turns, np.arange(len(turns)))
                    i0, j0 = min(int(u), len(zs) - 2), min(int(k), len(turns) - 2)
                    u, k = u - i0, k - j0
                    r = (1 - u) * ((1 - k) * far[i0, j0] + k * far[i0, j0 + 1]) + u * ((1 - k) * far[i0 + 1, j0] + k * far[i0 + 1, j0 + 1])
                    q = np.array([mid[0] + r * _m.cos(a), mid[1] + r * _m.sin(a)])
                shift[i] = (1.0 - w) * shift[i] + w * np.array([q[0] - p[0], q[1] - p[1], 0.0])
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        e = np.concatenate([e, e[:, ::-1]])
        count = np.bincount(e[:, 0], minlength=len(v))[:, None]
        for _ in range(12):                                     # even out the shift over the cloth
            total = np.zeros_like(shift)
            np.add.at(total, e[:, 0], shift[e[:, 1]])
            shift = 0.5 * shift + 0.5 * total / count
        out = v + shift
        trunk = np.flatnonzero((arm < 0.5) & (v[:, 2] > bottom + 0.004) & (v[:, 2] < az + (0.08 if hang else 0.0)))
        for _ in range(40 if hang else 10):                     # and the cloth itself over the trunk
            total = np.zeros_like(out)
            np.add.at(total, e[:, 0], out[e[:, 1]])
            out[trunk] = 0.5 * out[trunk] + 0.5 * (total / count)[trunk]
        if hang:                                                # the chest over the bust: off the skin first, then evened again
            much = (_smoothstep((aside - 0.085) / 0.05) * _smoothstep((v[:, 2] - az + 0.05) / 0.03) * _smoothstep((az + 0.12 - v[:, 2]) / 0.03))[:, None]
            for _ in range(4):
                out = self._clear(out, 0.6 * lift)
                for _ in range(8):
                    total = np.zeros_like(out)
                    np.add.at(total, e[:, 0], out[e[:, 1]])
                    out += 0.5 * much * (total / count - out)
        out = self._clear(out, 0.6 * lift)
        out[:, 2] = np.where(np.abs(v[:, 2] - bottom) < 1e-5, bottom, out[:, 2])
        obj = self._garment(out, t, rgb, name, rim=rim, collection=collection)
        if rim:                                                 # nor may its turned edge touch the skin
            co = np.empty(3 * len(obj.data.vertices), np.float32)
            obj.data.vertices.foreach_get("co", co)
            co = self._clear(co.reshape(-1, 3), 0.0015)
            obj.data.calc_loop_triangles()
            tris = [tuple(q.vertices) for q in obj.data.loop_triangles]
            for _ in range(6):                                  # and a long triangle may cut a round back: lift it off
                low = sorted({q for i, _ in BVHTree.FromPolygons([tuple(p) for p in co], tris).overlap(self.bvh) for q in tris[i]})
                if not low:
                    break
                for q in low:
                    at, way, _, far = self.bvh.find_nearest(Vector(co[q]))
                    co[q] = np.array(at) + np.array(way) * (far + 0.0006)
            obj.data.vertices.foreach_set("co", co.astype(np.float32).ravel())
            obj.data.update()
        self.underlayer_bottom_z, self.underlayer_obj = float(bottom), obj
        return obj

    def trousers(self, top=None, hem=0.095, lift=0.006, rgb=(0.050, 0.052, 0.058), name="Trousers", collection=None):
        """Slim straight trousers to the ankle, lofted round the figure: they lie on the convex outline of the hips and
        fall straight from the seat and the thigh to the hem, over the hollows of the seat, the knee and the calf."""
        L = self.landmarks
        top = L["waist_z"] - 0.035 if top is None else top
        fork = L["crotch_z"] - 0.022
        zs = np.concatenate([np.linspace(top, fork, 22), np.linspace(fork, hem, 46)[1:]])
        nf, outer, inner = 21, 44, 14
        ax_top = 0.088 * self.height / BODY_SPECS[self.kind]["height"]
        low = self.loops(hem + 0.03)
        foot = _area_centroid(max(low, key=lambda l: float(l[:, 0].mean())))
        high = _area_centroid(_hull_ring(np.concatenate([l for l in self.loops(fork - 0.03)]) * np.array([1.0, 1.0, 1.0])))

        def centre(z):
            k = np.clip((fork - z) / (fork - hem), 0.0, 1.0)
            return np.array([ax_top + (foot[0] - ax_top) * k, high[1] + (foot[1] - high[1]) * k])

        def reach(ring, o, d):
            """How far from *o* along *d* the convex outline *ring* is."""
            a = ring - o
            b = np.roll(a, -1, axis=0)
            e = b - a
            den = d[0] * e[:, 1] - d[1] * e[:, 0]
            den = np.where(np.abs(den) < 1e-12, 1e-12, den)
            r = (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / den
            s = (a[:, 0] * d[1] - a[:, 1] * d[0]) / den
            ok = (r > 0) & (s >= -1e-9) & (s <= 1 + 1e-9)
            return float(r[ok].max()) if ok.any() else 0.0

        rings = []
        for z in zs:
            loops = [l for l in self.loops(z) if len(l) > 5]
            if z < fork - 1e-9:
                loops = [max(loops, key=lambda l: float(l[:, 0].mean()))]
            rings.append(_hull_ring(np.concatenate(loops))[:, :2])
        # the angles of the columns round the leg: from the centre front round the outside to the centre back, then inside
        ends = []
        for i in range(nf + 1):
            o = centre(zs[i])
            y0, y1 = (float(rings[i][np.argmin(np.where(np.sign(rings[i][:, 1] - o[1]) == s, np.abs(rings[i][:, 0]), 9.0)), 1]) for s in (-1, 1))
            ends.append((_m.atan2(y0 - lift - o[1], -o[0]), _m.atan2(y1 + lift - o[1], -o[0])))
        n = outer + inner
        R, A = np.zeros((len(zs), n)), np.zeros((len(zs), n))
        for i, z in enumerate(zs):
            a0, a1 = ends[min(i, nf)]                            # a0 in (-pi, -pi/2), a1 in (pi/2, pi)
            A[i, :outer + 1] = np.linspace(a0, a1, outer + 1)
            A[i, outer + 1:] = np.linspace(a1, a0 + 2 * _m.pi, inner + 1)[1:-1]
            o = centre(z)
            for j in range(n):
                R[i, j] = reach(rings[i], o, np.array([_m.cos(A[i, j]), _m.sin(A[i, j])]))
        for j in range(n):                                       # the cloth goes straight over a hollow
            first = 0 if j <= outer else nf + 1
            rows = list(range(first, len(zs)))
            keep = []
            for i in rows:
                while len(keep) > 1 and (R[keep[-1], j] - R[keep[-2], j]) * (zs[keep[-2]] - zs[i]) <= (R[i, j] - R[keep[-2], j]) * (zs[keep[-2]] - zs[keep[-1]]):
                    keep.pop()
                keep.append(i)
            straight = np.interp(-zs[rows], -zs[keep], R[keep, j])
            R[rows, j] = straight + lift + 0.004 * _smoothstep((L["hip_z"] - zs[rows]) / 0.3) + 0.010 * _smoothstep((fork - zs[rows]) / (fork - hem))
        for i, z in enumerate(zs):                               # the pressed crease down the front and the back of the leg
            for mid in (-0.5 * _m.pi, 0.5 * _m.pi):
                R[i] += 0.0035 * _smoothstep((L["hip_z"] - z) / 0.15) * np.maximum(1.0 - np.abs((A[i] - mid + _m.pi) % (2 * _m.pi) - _m.pi) / 0.30, 0.0) ** 2
        pts = np.zeros((len(zs), n, 3))
        for i, z in enumerate(zs):
            o = centre(z)
            pts[i, :, 0], pts[i, :, 1], pts[i, :, 2] = o[0] + R[i] * np.cos(A[i]), o[1] + R[i] * np.sin(A[i]), z
        # the fork: at that row the inside columns lie on the centre plane; below it the leg rounds off
        front, back = pts[nf, 0, 1], pts[nf, outer, 1]
        dent = 0.022
        for i in range(nf + 1):                                  # the centre seams dip towards the fork
            k = _smoothstep((fork + 0.13 - zs[i]) / 0.13)
            for j, side in [(j, 1.0) for j in range(outer // 2)] + [(j, -1.0) for j in range(outer // 2, outer + 1)]:
                pts[i, j, 1] += side * dent * k * _m.exp(-(pts[i, j, 0] / 0.030) ** 2)
            pts[i, [0, outer], 0] = 0.0
        front, back = pts[nf, 0, 1], pts[nf, outer, 1]
        for m, j in enumerate(range(outer + 1, n)):
            pts[nf, j] = (0.0, back + (front - back) * (m + 1) / inner, fork - 0.010 * _m.sin(_m.pi * (m + 1) / inner))
        rest = pts.copy()
        for i in range(nf + 1, len(zs)):
            k = 1.0 - _smoothstep((fork - zs[i]) / 0.075)
            pts[i, :, :2] = (1 - k) * rest[i, :, :2] + k * (rest[nf, :, :2] + (centre(zs[i]) - centre(fork)))
            pts[i, :, 0] = np.maximum(pts[i, :, 0], 0.0035 * min(1.0, (i - nf) / 2.0))
        verts, index = [], -np.ones((2, len(zs), n), int)
        for s in range(2):
            for i in range(len(zs)):
                for j in range(n if i >= nf else outer + 1):
                    if s == 1 and i <= nf and (j in (0, outer) or (i == nf and j > outer)):
                        index[1, i, j] = index[0, i, j]           # shared on the centre plane
                        continue
                    index[s, i, j] = len(verts)
                    verts.append(pts[i, j] * (np.array([-1.0, 1.0, 1.0]) if s else 1.0))
        faces = []
        for s in range(2):
            for i in range(len(zs) - 1):
                for j in range(n if i >= nf else outer):
                    q = [index[s, i, j], index[s, i + 1, j], index[s, i + 1, (j + 1) % n], index[s, i, (j + 1) % n]]
                    faces.append(tuple(q[::-1] if s else q))
        verts = np.array(verts)
        e = np.array([(f[k], f[(k + 1) % 4]) for f in faces for k in range(4)])
        e = np.concatenate([e, e[:, ::-1]])
        count = np.bincount(e[:, 0], minlength=len(verts))[:, None]
        fixed = (np.abs(verts[:, 2] - top) < 1e-6) | (np.abs(verts[:, 2] - hem) < 1e-6)
        for _ in range(2):
            total = np.zeros_like(verts)
            np.add.at(total, e[:, 0], verts[e[:, 1]])
            verts = np.where(fixed[:, None], verts, 0.5 * verts + 0.5 * total / count)
        verts[index[:, -1].ravel(), :2] = verts[index[:, -2].ravel(), :2]       # the hem hangs straight below the row above it
        obj = self._garment(self._clear(verts, 0.6 * lift), faces, rgb, name, even=0, collection=collection)
        self.underlayer_top_z, self.underlayer_lower_obj = float(top), obj
        return obj

    def flats(self, rgb=None, name="Flats", collection=None):
        """A pair of ballet flats: a thin shell round the convex outline of each foot, almond-shaped at the toe, cut low, its
        opening close to the skin, on a thin sole."""
        L = self.landmarks
        sc = self.height / BODY_SPECS[self.kind]["height"]
        foot = self.verts[(self.verts[:, 0] > 0.0) & (self.verts[:, 2] < 0.075 * sc)]
        n, wall, upper = 144, 0.0034 * sc, 0.0040 * sc
        zs = np.concatenate([[0.0004, 0.0012, 0.0036, 0.0044], np.linspace(0.0070, 0.062, 16)]) * sc
        c = 0.5 * (foot[foot[:, 2] > 0.055 * sc][:, :2].min(axis=0) + foot[foot[:, 2] > 0.055 * sc][:, :2].max(axis=0))
        turn = np.linspace(0.0, 2.0 * _m.pi, n, endpoint=False)
        ray = np.column_stack([np.cos(turn), np.sin(turn)])
        reach = np.zeros((len(zs), n))
        for i, z in enumerate(zs):              # seen from above, the outline of all of the foot that is higher than z
            a = _hull_ring(foot[foot[:, 2] >= max(z - upper, 0.0)])[:, :2] - c
            e = np.roll(a, -1, axis=0) - a
            den = ray[:, :1] * e[:, 1] - ray[:, 1:] * e[:, 0]
            den = np.where(np.abs(den) < 1e-12, 1e-12, den)
            r = (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / den
            u = (a[:, 0] * ray[:, 1:] - a[:, 1] * ray[:, :1]) / den
            reach[i] = np.where((r > 0) & (u >= -1e-9) & (u <= 1 + 1e-9), r, 0.0).max(axis=1)
        close = reach.copy()
        for _ in range(4):
            reach = 0.5 * reach + 0.25 * (np.roll(reach, 1, axis=1) + np.roll(reach, -1, axis=1))
            reach[1:-1] = 0.5 * reach[1:-1] + 0.25 * (reach[:-2] + reach[2:])
        short = np.maximum(close - reach, 0.0).max(axis=0)       # what the smoothing took off the toes goes back on, rounded
        short = np.max([np.roll(short, k) for k in range(-5, 6)], axis=0)
        for _ in range(12):
            short = 0.5 * short + 0.25 * (np.roll(short, 1) + np.roll(short, -1))
        reach += short
        reach += wall + np.array([0.0, 0.0006, 0.0006, -0.0004] + [0.0] * (len(zs) - 4))[:, None] * sc      # the sole's edge stands out a little
        tip = int(np.argmin(c[1] + reach[4] * ray[:, 1]))        # the toe runs out a little: an almond, not a paddle
        off = np.angle(np.exp(1j * (turn - turn[tip])))
        reach += 0.009 * sc * np.exp(-(off / 0.20) ** 2) * (1.0 - 0.7 * _smoothstep(zs / (0.040 * sc)))[:, None]
        toe, heel = float((c[1] + reach * ray[:, 1]).min()), float((c[1] + reach * ray[:, 1]).max())
        length = heel - toe
        throat, back = toe + 0.17 * length, toe + 0.40 * length

        def above(y, z):                                        # > 0 inside the opening: round in front, open to the heel
            dip = 1.0 - _smoothstep((y - throat) / (back - throat))
            rise = _smoothstep((y - back) / (heel - 0.01 - back))
            return z - (0.0215 + 0.0435 * dip + 0.0235 * rise) * sc
        fine = np.linspace(zs[3], zs[-1], 400)
        rows, turned = 26, ((0.0006, 0.0008), (0.0018, 0.0008), (0.0024, -0.0004), (0.0024, -0.0060))
        grid = np.zeros((3 + rows + len(turned), n, 3))
        for k in range(n):                                      # every column of the shell ends on the opening
            r = np.interp(fine, zs, reach[:, k])
            p = np.column_stack([c[0] + r * ray[k, 0], c[1] + r * ray[k, 1], fine])
            f = above(p[:, 1], p[:, 2])
            m = int(np.argmax(f > 0.0)) if (f > 0.0).any() else len(f) - 1
            p = np.concatenate([p[:m], [p[m - 1] + (p[m] - p[m - 1]) * (f[m - 1] / (f[m - 1] - f[m]) if f[m] > 0.0 else 1.0)]])
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
            for i in range(3):
                grid[i, k] = (c[0] + reach[i, k] * ray[k, 0], c[1] + reach[i, k] * ray[k, 1], zs[i])
            for a in range(3):
                grid[3:3 + rows, k, a] = np.interp(np.linspace(0.0, s[-1], rows), s, p[:, a])
        inwards = np.zeros((n, 3))                              # the opening closes on the foot
        for k in range(n):
            skin, out = self.nearest(grid[2 + rows, k])
            inwards[k] = -max(0.0, float((grid[2 + rows, k] - skin) @ out) - (0.0030 - 0.0022 * float(_smoothstep((grid[2 + rows, k, 1] - heel + 0.05 * sc) / (0.04 * sc)))) * sc) * np.array([out[0], out[1], 0.35 * max(out[2], 0.0)])
        for _ in range(20):
            inwards = 0.5 * inwards + 0.25 * (np.roll(inwards, 1, axis=0) + np.roll(inwards, -1, axis=0))
        for i in range(rows):
            grid[3 + i] += inwards * float(_smoothstep((i / (rows - 1) - 0.25) / 0.75))
        round_ = 0.0016 * sc * np.sin(_m.pi * np.arange(rows) / (rows - 1))      # and the heel is round, not a wall
        grid[3:3 + rows, :, 1] += round_[:, None] * _smoothstep((grid[3:3 + rows, :, 1] - heel + 0.03 * sc) / (0.03 * sc))
        top = grid[2 + rows]
        up = top - grid[1 + rows]                                   # and is turned over there, down the inside
        up /= np.linalg.norm(up, axis=1)[:, None]
        side = np.cross(np.roll(top, -1, axis=0) - np.roll(top, 1, axis=0), up)
        side /= np.linalg.norm(side, axis=1)[:, None]
        for i, (inward, over) in enumerate(turned):
            grid[3 + rows + i] = top - sc * (inward * side - over * up)
        many = len(grid)
        v = np.concatenate([grid.reshape(-1, 3), [(c[0], c[1], zs[0])]])
        t = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n) for i in range(many - 1) for k in range(n)]
        t += [(i * n + k, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(many - 1) for k in range(n)]
        t = np.array(t + [(len(v) - 1, (k + 1) % n, k) for k in range(n)])
        both = np.concatenate([v, v * np.array([-1.0, 1.0, 1.0])])
        obj = self._garment(both, np.concatenate([t, t[:, ::-1] + len(v)]), rgb, name, kind="shoe", rim=0.0, even=0, collection=collection)
        _worn(obj, toe + 0.30 * length, float(c[0]), sc)
        self.shoes_obj = obj
        return obj

    def _pieces(self, name, pieces, tones, collection=None):
        """One static object from *pieces* [(verts, faces, tone)], where *tones* {tone: (rgb, roughness)}."""
        verts, faces, slot, base = [], [], [], 0
        for v, f, tone in pieces:
            verts.append(np.asarray(v, float))
            faces += [tuple(int(i) + base for i in q) for q in f]
            slot += [list(tones).index(tone)] * len(f)
            base += len(v)
        mesh = _make_mesh(name, np.concatenate(verts), faces)
        for key, (rgb, rough) in tones.items():
            if isinstance(rough, str):                       # a kind of trimming()
                mesh.materials.append(trimming(f"{name} {key}", rough, rgb))
                continue
            mat = bpy.data.materials.new(f"{name} {key}")
            mat.use_nodes = True
            shader = [nd for nd in mat.node_tree.nodes if nd.type == "BSDF_PRINCIPLED"][0]
            shader.inputs["Base Color"].default_value = (*rgb, 1.0)
            shader.inputs["Roughness"].default_value = rough
            mesh.materials.append(mat)
        mesh.polygons.foreach_set("material_index", slot)
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()
        self._split_long(mesh, 9.0)                                        # only takes the slivers out
        obj = bpy.data.objects.new(name, mesh)
        (collection or bpy.context.scene.collection).objects.link(obj)
        self.worn.append(obj)
        obj["ppf_static"] = True
        return obj

    def shoes(self, rgb=(0.022, 0.012, 0.008), name="Shoes", collection=None):
        """A pair of men's lace-up shoes (derby): a cap toe, open lacing over a tongue, a welted sole and a low heel. For
        the male figure. Closed round the foot, open at the ankle under a trouser hem."""
        if self.kind != "male":
            raise ValueError("shoes() are cut for the male figure; the female figure wears flats()")
        k = self.height / BODY_SPECS["male"]["height"]
        line = lambda y, at, to: np.interp(y, np.array(at) * 1e-3, np.array(to) * 1e-3)
        toe, heel = -0.204, 0.094                               # the ends of the last; toes point to -y
        middle = lambda y: 0.127 + 0.078 * (0.088 - y)
        fine = np.linspace(toe, heel, 300)

        def smooth(at, to):                                     # a curve through (y, value) in millimetres, without corners
            q = line(fine, at, to)
            for _ in range(160):
                q[1:-1] = 0.25 * q[:-2] + 0.5 * q[1:-1] + 0.25 * q[2:]
            return lambda y: np.interp(y, fine, q)
        inner = smooth((-204, -150, -120, -90, -60, -30, 0, 30, 60, 94), (41, 45, 44.5, 43, 41, 40, 41, 42.5, 38, 32))
        outer = smooth((-204, -150, -120, -90, -60, -30, 0, 30, 60, 94), (33, 49, 57, 59, 56, 49, 42, 38.5, 34, 30))
        top = smooth((-204, -170, -150, -122, -92, -62, -40, -20, 0, 94), (28, 30.5, 34, 43, 57, 75, 90, 112, 135, 135))
        square = smooth((-204, -100, -50, 0, 94), (2.5, 2.3, 2.15, 3.6, 3.6))                     # 2: an ellipse; more: boxier
        ground = lambda y: 0.0035 * _smoothstep((-0.150 - y) / 0.05) + 0.017 * _smoothstep((y + 0.055) / 0.075)      # under the sole
        welt = lambda y: ground(y) + 0.0090                     # the seam between the upper and the sole

        def cap(y, front, back, n):                             # how the last closes at its two ends
            a = np.clip(1.0 - (y - toe) / front, 0.0, 1.0)
            b = np.clip(1.0 - (heel - y) / back, 0.0, 1.0)
            return (1.0 - np.maximum(a, b) ** n) ** (1.0 / n)

        def last(y, turn, lift=0.0):
            """The point of the last at *y* and angle *turn* (0 the inner welt, pi/2 the ridge, pi the outer welt)."""
            c, s = np.cos(turn), np.sin(turn)
            n = 1e3 * square(y)
            side = np.where(c > 0.0, -inner(y), outer(y)) * cap(y, 0.074, 0.042, 2.4) * np.abs(c) ** (2.0 / n)
            rise = (top(y) - welt(y)) * cap(np.minimum(y, 0.0), 0.030, 0.010, 3.0) * np.abs(s) ** (2.0 / n)
            return np.stack([middle(y) + side, np.broadcast_to(y, np.shape(side)), welt(y) + rise], axis=-1)
        rows = np.concatenate([toe + 0.030 * (1.0 - np.cos(np.linspace(0.0, 0.5 * _m.pi, 16))), np.linspace(toe + 0.030, heel - 0.022, 38)[1:-1],
                               heel - 0.022 * (1.0 - np.cos(np.linspace(0.5 * _m.pi, 0.0, 12)))])
        turns = np.linspace(0.0, _m.pi, 41)
        nr, nt = len(rows), len(turns)
        v = last(rows[:, None], turns[None, :]).reshape(-1, 3)
        t = np.array([q for i in range(nr - 1) for j in range(nt - 1) for a in (i * nt + j,)
                      for q in ((a, a + 1, a + nt + 1), (a, a + nt + 1, a + nt))])
        one = np.arange(len(v))                                 # at both ends the two sides meet in one line
        for row in (0, (nr - 1) * nt):
            one[row + np.arange(nt)] = row + np.minimum(np.arange(nt), nt - 1 - np.arange(nt))
        t = one[t]
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
        nrm = _smooth_normals(v, t, iters=1)
        if ((v[:, 2] - 0.05) * nrm[:, 2]).sum() < 0.0:
            t, nrm = t[:, ::-1], -nrm
        rim = smooth((-204, -60, -36, -12, 25, 60, 94), (150, 112, 99, 80, 67, 73, 83))
        across = lambda q: np.abs(q[:, 0] - middle(q[:, 1]))

        def mouth(q):                                           # > 0 above the edge round the ankle
            return q[:, 2] - rim(q[:, 1])

        def quarters(q):                                        # <= 0 on the two flaps that carry the laces
            low = 1.0 - np.clip((q[:, 2] - welt(q[:, 1])) / (top(q[:, 1]) - welt(q[:, 1])), 0.0, 1.0)
            a, b = (-0.088 + 0.040 * _smoothstep(low * 1.15)) - q[:, 1], 0.0085 - across(q)
            return 0.5 * (a + b + np.sqrt((a - b) ** 2 + 0.010 ** 2))
        toecap = lambda q: q[:, 1] + 0.148 - 6.0 * across(q) ** 2

        def layer(lift, *fields):
            """The part of the last inside all *fields*, *lift* above it, its edges turned down."""
            a, f, n = v, t, nrm
            for field in fields:
                a, f, n = _refine(a, f, n, field, 0.002, rounds=2 if field is mouth else 1)
                a, f, n = _clip(a, f, field(a), n)
            n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            f = np.asarray(f)
            e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
            have = {(int(p), int(q)) for p, q in e}
            rim = [(p, q) for p, q in have if (q, p) not in have]
            out, count = a + n * lift, len(a)
            down = {p: count + i for i, p in enumerate(sorted({p for r in rim for p in r}))}
            turned = np.array([a[p] + n[p] * (lift - d) for d in (0.0, 0.0010 + lift) for p in down])      # its own points: a sharp edge
            return np.concatenate([out, turned]), [tuple(r) for r in f] + [(down[q], down[p], down[p] + len(down), down[q] + len(down)) for p, q in rim]
        parts = [(*layer(0.0, mouth), "leather"), (*layer(0.0009, toecap), "leather"), (*layer(0.0016, mouth, quarters), "leather")]

        # The sole: rings round the outline of the last, from the welt down.
        y = np.concatenate([rows, rows[::-1]])
        edge = np.concatenate([last(rows, np.zeros(nr)), last(rows[::-1], np.full(nr, _m.pi))])
        way = np.roll(edge, -1, axis=0)[:, :2] - np.roll(edge, 1, axis=0)[:, :2]
        out = np.column_stack([way[:, 1], -way[:, 0]]) / np.linalg.norm(way, axis=1)[:, None]
        if (out * (edge[:, :2] - edge[:, :2].mean(axis=0))).sum() < 0.0:
            out = -out
        n = len(edge)

        def slab(rings, keep=None):
            pts = np.concatenate([np.column_stack([edge[:, :2] + out * np.asarray(off)[..., None], z]) for off, z in rings])
            quads = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(len(rings) - 1) for j in range(n)]
            foot = (len(rings) - 1) * n
            quads += [(foot + j, foot + (j + 1) % n, foot + (n - 2 - j) % n, foot + (n - 1 - j) % n) for j in range(nr - 1)]
            return pts, quads
        g, w = ground(y), welt(y)
        parts.append((*slab([(-0.004, w + 0.0002), (0.0034, w + 0.0002), (0.0044, w - 0.0008), (0.0044, w - 0.0030), (0.0036, w - 0.0036),
                             (0.0040, w - 0.0042), (0.0040, g + 0.0010), (0.0030, g)]), "sole"))
        waist = _smoothstep((y + 0.060) / 0.030) * (1.0 - _smoothstep((y - 0.022) / 0.004))      # drawn in under the arch, in front of the heel
        draw = 0.0025 - waist * np.where(np.arange(n) < nr, 0.0085, 0.0060)
        parts.append((*slab([(draw, g + 0.0005), (draw, g * 0.35), (draw - 0.0005, np.zeros(n)), ]), "sole"))
        # The laces: straight bars from flap to flap.
        for at in (-0.0785, -0.0675, -0.0565, -0.0455):
            path = last(np.full(41, at), np.linspace(0.5 * _m.pi - 0.62, 0.5 * _m.pi + 0.62, 41))
            path = path[np.abs(path[:, 0] - middle(at)) < 0.0165]
            u = np.linspace(-1.0, 1.0, 13)
            q = np.column_stack([np.interp(u, np.linspace(-1, 1, len(path)), path[:, i]) for i in range(3)])
            q[:, 2] += 0.0030 - 0.0022 * np.abs(u) ** 6          # its ends go down into the eyelets
            along = np.gradient(q, axis=0)
            along /= np.linalg.norm(along, axis=1)[:, None]
            up = np.cross(along, (0.0, 1.0, 0.0))
            up *= np.sign(up[:, 2:3])
            fore = np.cross(up, along)
            a = np.linspace(0.0, 2.0 * _m.pi, 8, endpoint=False)
            tube = (q[:, None, :] + 0.0019 * np.cos(a)[None, :, None] * fore[:, None, :] + 0.0011 * np.sin(a)[None, :, None] * up[:, None, :]).reshape(-1, 3)
            quads = [(i * 8 + j, i * 8 + (j + 1) % 8, (i + 1) * 8 + (j + 1) % 8, (i + 1) * 8 + j) for i in range(12) for j in range(8)]
            parts.append((tube, quads + [tuple(range(8)), tuple(range(96, 104))], "lace"))
        # A dark sock, from inside the shoe to under the trousers.
        a, f, n = self.core_verts / k, self.core_tris, _smooth_normals(self.core_verts, self.core_tris, iters=2)
        for field in (lambda q: 0.050 - q[:, 2], lambda q: q[:, 2] - 0.170, lambda q: -q[:, 0]):
            a, f, n = _clip(a, f, field(a), n)
        parts.append((a + 0.0014 * n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9), [tuple(q) for q in f], "sock"))
        pair = [(p * k, f, tone) for p, f, tone in parts] + [(p * k * (-1.0, 1.0, 1.0), [q[::-1] for q in f], tone) for p, f, tone in parts]
        self.shoes_obj = self._pieces(name, pair, {"leather": (rgb, "shoe"), "sole": (tuple(0.5 * c for c in rgb), 0.55), "lace": (tuple(0.6 * c for c in rgb), 0.75), "sock": ((0.016, 0.017, 0.020), 0.9)}, collection)
        _worn(self.shoes_obj, -0.112 * k, middle(-0.112) * k, k)
        return self.shoes_obj

    def shirt(self, bottom=None, lift=0.0028, cuff=0.028, rgb=(0.60, 0.60, 0.585), name="Shirt", collection=None):
        """A white dress shirt worn under a jacket, for the male figure: a collar with a stand, a buttoned placket, long
        sleeves with cuffs that end *cuff* beyond the wrist. It lies *lift* off the convex outline of the trunk, as slim
        as ``underlayer("tee")``; the collar stands about 4 mm off the neck and its leaf 5 mm further out. *bottom*
        is its hem (just under the waist by default, tucked into the trousers)."""
        if self.kind != "male":
            raise ValueError("shirt() is cut for the male figure")
        L = self.landmarks
        k = self.height / BODY_SPECS["male"]["height"]
        E, W, H = (np.asarray(L[key], float) for key in ("elbow_r", "wrist_r", "hand_tip_r"))
        bottom = L["waist_z"] - 0.065 * k if bottom is None else bottom
        base = self.tee(bottom=bottom, sleeve=None, lift=lift, sleeve_lift=0.0015, rim=0.0, name="_shirt")
        cloth = np.array([p.co[:] for p in base.data.vertices])
        faces = [tuple(p.vertices) for p in base.data.polygons]
        old, tint = base.data, base.data.materials[0]
        bpy.data.objects.remove(base)
        bpy.data.meshes.remove(old)
        bpy.data.materials.remove(tint)
        parts = [(cloth, faces, "cloth")]
        tree = BVHTree.FromPolygons([tuple(p) for p in cloth], faces)

        def grid(rows, closed):
            n, m = rows.shape[:2]
            return [(i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j) for i in range(n - 1) for j in range(m if closed else m - 1)]

        def even(q, times, closed):                             # smooth a line or ring of values
            q = np.array(q, float)
            for _ in range(times):
                r = 0.5 * q + 0.25 * (np.roll(q, 1, axis=0) + np.roll(q, -1, axis=0))
                q = r if closed else np.concatenate([q[:1], r[1:-1], q[-1:]])
            return q

        # The cuffs: a firm band round the wrist, from 5 cm above it to *cuff* beyond.
        axis = _unit(W - E)
        e1 = _unit(np.cross(axis, (0.0, 1.0, 0.0)))
        e2 = np.cross(axis, e1)
        along, m = np.linspace(-0.052 * k, cuff, 7), 56
        reach = np.empty((len(along), m))
        turn = np.linspace(0.0, 2.0 * _m.pi, m, endpoint=False)
        ray = np.column_stack([np.cos(turn), np.sin(turn)])
        for i, d in enumerate(along):                           # the convex outline of the arm there
            o = W + axis * d
            pts = [self.bvh.ray_cast(Vector(o), Vector(e1 * c + e2 * s), 0.09) for c, s in ray]
            flat = np.array([((np.array(p[0]) - o) @ e1, (np.array(p[0]) - o) @ e2) for p in pts if p[0] is not None])
            hull = np.array(_hull(flat))
            edge = np.roll(hull, -1, axis=0) - hull
            normal = np.column_stack([edge[:, 1], -edge[:, 0]]) / np.linalg.norm(edge, axis=1)[:, None]
            far, face = (hull * normal).sum(axis=1), ray @ normal.T
            reach[i] = np.where(face > 1e-6, far / np.maximum(face, 1e-6), 9.0).min(axis=1)
        straight = np.max([even(reach[i], 6, True) for i in range(len(along))], axis=0) * 0.35 + even(reach, 8, False) * 0.65
        reach = np.maximum(even(np.maximum(straight, reach).T, 4, True).T, reach) + 0.0058 * k
        rings = [(d, r) for d, r in zip(along, reach)]
        rings = [(along[0], reach[0] - 0.0013)] + rings + [(cuff + 0.0004, reach[-1] - 0.0006), (cuff, reach[-1] - 0.0014), (cuff - 0.012, reach[-1] - 0.0014)]
        band = np.array([W + axis * d + r[:, None] * (ray[:, :1] * e1 + ray[:, 1:] * e2) for d, r in rings])
        quads = grid(band, True)
        parts += [(band.reshape(-1, 3), quads, "cloth"), (band.reshape(-1, 3) * (-1.0, 1.0, 1.0), [q[::-1] for q in quads], "cloth")]

        # The collar: a stand round the neck. The angle runs round from the centre front.
        m = 96
        phi = np.linspace(0.0, 2.0 * _m.pi, m, endpoint=False)
        out = np.column_stack([np.sin(phi), -np.cos(phi), np.zeros(m)])
        zn, rear = L["neck_base_z"], 0.5 - 0.5 * np.cos(phi)
        o = np.array([0.0, 0.012 * k, 0.0])
        low, high = zn - 0.004 * k + 0.021 * k * rear, zn + 0.028 * k + 0.026 * k * rear
        levels = np.linspace(0.0, 1.0, 6)
        r = np.empty((6, m))
        for i, u in enumerate(levels):
            for j in range(m):
                z = low[j] + (high[j] - low[j]) * u
                hit = self.core.ray_cast(Vector(o + (0.0, 0.0, max(z, zn + 0.024 * k * (1.0 - rear[j]) + 0.020 * k * rear[j]))), Vector(out[j]), 0.3)[0]
                r[i, j] = np.linalg.norm(np.array(hit)[:2] - o[:2])
            r[i] = np.maximum(even(r[i], 10, True), r[i]) + 0.0044 * k
        r = even(r, 3, True)
        stand = np.array([o + out * r[i][:, None] + np.column_stack([np.zeros((m, 2)), low + (high - low) * u]) for i, u in enumerate(levels)])
        for j in range(m):                                      # it ends where it meets the shoulder, just above the skin
            hit = self.bvh.ray_cast(Vector(stand[-1, j] - out[j] * 0.0030), Vector((0.0, 0.0, -1.0)), 0.2)[0]
            foot = low[j] - 0.004 * k if hit is None else max(low[j] - 0.004 * k, hit[2] + 0.0022)
            stand[:, j, 2] = foot + (high[j] - foot) * levels
        stand[:-1] = self._clear(stand[:-1].reshape(-1, 3), 0.0034).reshape(5, m, 3)
        inside = stand[::-1] - out * 0.0012
        tube = np.concatenate([stand, (0.5 * (stand[-1] + inside[0]) + (0.0, 0.0, 0.0006))[None], inside[:4]])
        quads = grid(tube, True)
        parts.append((tube.reshape(-1, 3), quads, "cloth"))

        # The leaf: it folds over the top of the stand and falls, 4.4 cm behind and 7.5 cm at the points.
        both = BVHTree.FromPolygons([tuple(p) for p in np.concatenate([cloth, stand.reshape(-1, 3)])],
                                    faces + [tuple(i + len(cloth) for i in q) for q in grid(stand, True)])
        start = 0.075
        ang = np.linspace(start, 2.0 * _m.pi - start, 109)
        off = np.minimum(ang, 2.0 * _m.pi - ang)
        point = np.clip(1.0 - (off - start) / 1.9, 0.0, 1.0) ** 1.7
        length = (0.044 + 0.031 * point) * k
        side = np.sin(0.62 * (1.0 - _smoothstep((off - start) / 1.25))) * np.sign(_m.pi - ang)
        way = np.column_stack([np.sin(ang), -np.cos(ang), np.zeros(len(ang))])
        cross = np.column_stack([np.cos(ang), np.sin(ang), np.zeros(len(ang))])
        wrap = lambda q: np.interp(ang, np.append(phi, 2.0 * _m.pi), np.append(q, q[0]))
        p = o + way * wrap(r[-1])[:, None]
        p[:, 2] = wrap(high)
        steps, gap = 14, 0.0022
        leaf = [p + way * 0.0001 + (0.0, 0.0, 0.0008), p + way * 0.0012 + (0.0, 0.0, 0.0022), p + way * 0.0028 + (0.0, 0.0, 0.0010)]
        fall = np.column_stack([np.zeros((len(ang), 2)), -np.ones(len(ang))]) + cross * side[:, None]
        fall /= np.linalg.norm(fall, axis=1)[:, None]
        for _ in range(steps):
            old = leaf[-1]
            q = old + fall * (length / steps)[:, None]
            for _ in range(3):
                for j in range(len(q)):
                    near, normal, _, d = both.find_nearest(Vector(q[j]))
                    away = np.array(q[j]) - np.array(near)
                    if d < gap or away @ np.array(normal) < 0.0:
                        q[j] = np.array(near) + np.array(normal) * gap
                q = old + (q - old) * ((length / steps) / np.maximum(np.linalg.norm(q - old, axis=1), 1e-9))[:, None]
            leaf.append(even(q, 1, False))
        leaf = np.array(leaf)
        for _ in range(6):                                      # iron it
            inner = leaf[2:-1].copy()
            leaf[2:-1] = 0.4 * inner + 0.3 * (leaf[1:-2] + leaf[3:])
            leaf[2:] = 0.5 * leaf[2:] + 0.25 * (np.concatenate([leaf[2:, :1], leaf[2:, :-1]], axis=1) + np.concatenate([leaf[2:, 1:], leaf[2:, -1:]], axis=1))
        for i in range(2, len(leaf)):
            for j in range(len(ang)):
                near, normal, _, d = both.find_nearest(Vector(leaf[i, j]))
                if d < 0.75 * gap or (leaf[i, j] - np.array(near)) @ np.array(normal) < 0.0:
                    leaf[i, j] = np.array(near) + np.array(normal) * 0.75 * gap
        n, m = leaf.shape[:2]
        quads = grid(leaf, False)
        flat = leaf.reshape(-1, 3)
        normals = _smooth_normals(flat, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]), iters=2)
        if (normals.reshape(n, m, 3)[6] * way).sum() < 0.0:
            normals = -normals
        rim = [i * m for i in range(n)] + [(n - 1) * m + j for j in range(1, m)] + [i * m + m - 1 for i in range(n - 2, -1, -1)] + list(range(m - 2, 0, -1))
        nv = len(flat)
        sheet = np.concatenate([flat + normals * 0.0013, flat])
        parts.append((sheet, quads + [tuple(q + nv for q in f[::-1]) for f in quads] + [(a, b, b + nv, a + nv) for a, b in zip(rim, rim[1:] + rim[:1])], "cloth"))

        # The placket down the centre front, and its buttons.
        def front(x, z):
            hit, normal, _, _ = tree.ray_cast(Vector((x, -0.5, z)), Vector((0.0, 1.0, 0.0)), 1.0)
            return np.array(hit), np.array(normal)
        bottom = self.underlayer_bottom_z
        heights, xs = np.linspace(bottom + 0.004, zn - 0.002 * k, 44), np.linspace(-0.0165, 0.0165, 7)
        strip = np.array([[front(x, z)[0] for x in xs] for z in heights])
        for _ in range(4):
            strip[1:-1, :, 1] = 0.5 * strip[1:-1, :, 1] + 0.25 * (strip[:-2, :, 1] + strip[2:, :, 1])
        strip = np.concatenate([strip[:, :1] + (0.0, 0.0008, 0.0), strip - (0.0, 0.0012, 0.0), strip[:, -1:] + (0.0, 0.0008, 0.0)], axis=1)
        parts.append((strip.reshape(-1, 3), grid(strip, False), "cloth"))
        collar = np.array([0.0, o[1] - r[2, 0], low[0] + 0.45 * (high[0] - low[0])])
        spots = [(collar, np.array([0.0, -1.0, 0.0]))]
        z = zn - 0.050 * k
        while z > bottom + 0.03:
            p, normal = front(0.0, z)
            spots.append((p - (0.0, 0.0012, 0.0), _unit(normal * (0.0, 1.0, 1.0))))
            z -= 0.085 * k
        a = np.linspace(0.0, 2.0 * _m.pi, 20, endpoint=False)
        for p, normal in spots:
            normal = normal if normal[1] < 0.0 else -normal
            u = np.array([1.0, 0.0, 0.0])
            w = np.cross(normal, u)
            disc = np.array([p + normal * h + rad * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w)
                             for rad, h in ((0.0054, 0.0), (0.0055, 0.0014), (0.0050, 0.0020), (0.0040, 0.0019), (0.0033, 0.0014))])
            parts.append((disc.reshape(-1, 3), grid(disc, True) + [tuple(range(80, 100))], "button"))
            for s in (-0.0011, 0.0011):                         # the thread through its holes
                c = p + normal * 0.00165 + s * u
                parts.append((np.array([c + i * 0.0004 * u + j * 0.0016 * w for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]), [(0, 1, 2, 3)], "thread"))
        obj = self._pieces(name, parts, {"cloth": (rgb, "jersey"), "button": ((0.80, 0.79, 0.75), 0.25), "thread": ((0.45, 0.44, 0.42), 0.8)}, collection)
        self.underlayer_obj = obj
        return obj

    def underwear(self, top=None, lower="briefs"):
        """The plain underlayers a figure wears when the garments over it leave the body bare: a *top* (a style of
        ``underlayer``, none by default) and trunks or briefs (*lower*: "briefs", "boxers" or None). Returns the objects.
        Use it for a man under a short jacket, shirt or top, and for either figure under a skirt, when the real garment
        does not reach the waist: ``body.underwear("tee")``."""
        out = []
        if lower:
            out.append(self.underlayer(lower, name="Underwear"))
        if top:
            out.append(self.underlayer(top, name="Undershirt"))
        return out

    def loops(self, z):
        """Closed outlines of the trunk and legs (no arms) at height z, each an (n, 3) array."""
        key = round(float(z), 4)
        if key not in self._slices:
            self._slices[key] = _loops(self.core_verts, self.core_tris, key)
        return self._slices[key]

    def circumference(self, z):
        """Girth at height z in metres: the outline of the trunk, or the convex outline of both legs
        below the crotch (the tape measure round the hips)."""
        loops = [l for l in self.loops(z) if len(l) > 5]
        if len(loops) == 1:
            l = loops[0]
            return float(np.sum(np.linalg.norm(np.roll(l, -1, axis=0)[:, :2] - l[:, :2], axis=1)))
        return _hull_perimeter(np.concatenate(loops))

    def axis_at(self, z, x_hint=0.0):
        """A point inside the figure at height z: the centre of the outline whose centre is nearest x_hint
        (the trunk, or the leg on that side below the crotch)."""
        loops = [l for l in self.loops(z) if len(l) > 5]
        if not loops:
            return np.array([0.0, 0.0, z])
        big = [l for l in loops if max(np.ptp(l[:, 0]), np.ptp(l[:, 1])) > 0.05]     # not the sliver at the top of a shoulder
        loops = big or loops
        near = min(loops, key=lambda l: abs(float(l[:, 0].mean()) - x_hint))
        c = _area_centroid(near)
        return np.array([c[0], c[1], z])

    def surface(self, x, y, z, lift=0.0, core=True):
        """(point, normal): where the horizontal ray from the body axis at height z through (x, y) leaves
        the surface, pushed *lift* along the normal. The axis is the centre of the outline nearest x. With
        ``core`` the arms are ignored."""
        o = self.axis_at(z, x)
        d = np.array([x - o[0], y - o[1], 0.0])
        if np.linalg.norm(d) < 1e-9:
            d = np.array([0.0, -1.0, 0.0])
        d = d / np.linalg.norm(d)
        hit, n, _, dist = (self.core if core else self.bvh).ray_cast(Vector(o), Vector(d), 2.0)
        if hit is None:
            raise ValueError(f"no surface at z={z:.3f} towards ({x:.3f}, {y:.3f})")
        hit, n = np.array(hit), np.array(n)
        if core:        # at the shoulder the finished mesh bulges beyond the trunk (the arm's root): take its skin there
            fh, fn, _, fd = self.bvh.ray_cast(Vector(o), Vector(d), 2.0)
            if fh is not None and 0.0 <= fd - dist < 0.02 and abs(hit[0]) > 0.10 and z > 1.0:
                hit, n = np.array(fh), np.array(fn)
        if lift:
            n = self._lift_direction(hit, n)
        return hit + n * lift, n

    def _lift_direction(self, p, n):
        """The smoothed trunk normal at p (the normal itself away from the trunk)."""
        q, _, i, dist = self.core.find_nearest(Vector(p))
        if q is None or dist > 0.03:
            return n
        t = self.core_tris[i]
        a, b, c = (self.core_verts[t[k]] for k in range(3))
        w = np.linalg.lstsq(np.stack([a - c, b - c], axis=1), np.asarray(q) - c, rcond=None)[0]
        m = self.core_normals[t[0]] * w[0] + self.core_normals[t[1]] * w[1] + self.core_normals[t[2]] * (1 - w[0] - w[1])
        return m / max(float(np.linalg.norm(m)), 1e-12)

    def surface_point(self, x, y, z, lift=0.0, core=True):
        return self.surface(x, y, z, lift, core)[0]

    def radial(self, z, theta, lift=0.0, x_hint=0.0, core=True):
        """The surface point at angle theta (0 = +X, -pi/2 = front) round the axis at height z."""
        o = self.axis_at(z, x_hint)
        return self.surface(o[0] + _m.cos(theta), o[1] + _m.sin(theta), z, lift, core)[0]

    def limb(self, p0, p1, t, theta, lift=0.0, up=(0.0, 1.0, 0.0), radial_lift=False):
        """(point, normal) on the surface of a limb: the ray from the point at fraction t of the axis p0 -> p1
        outwards at angle theta round that axis (0 = along ``up`` made perpendicular to the axis, positive
        counter-clockwise looking from p1 to p0), against the whole figure. *lift* goes along the surface normal,
        or along the ray with ``radial_lift``."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        ax = _unit(p1 - p0)
        e1 = np.asarray(up, float)
        e1 = _unit(e1 - ax * float(e1 @ ax))
        e2 = np.cross(ax, e1)
        o = p0 + (p1 - p0) * t
        d = e1 * _m.cos(theta) + e2 * _m.sin(theta)
        hit, n, _, _ = self.bvh.ray_cast(Vector(o), Vector(d), 1.0)
        if hit is None:
            raise ValueError("no limb surface")
        n = np.array(n)
        return np.array(hit) + (d if radial_lift else n) * lift, n

    def hull_radial(self, z, theta, lift=0.0, x_hint=0.0):
        """The point at angle theta round the axis at height z on the convex outline of the trunk at that height
        (the tape measure, or a skirt over the hips that bridges the cleft and the waist), *lift* further out
        horizontally."""
        loops = [l for l in self.loops(z) if len(l) > 5]
        hull = _hull(np.concatenate(loops))
        o = self.axis_at(z, x_hint)[:2]
        d = np.array([_m.cos(theta), _m.sin(theta)])
        best = None
        for i in range(len(hull)):
            a, b = np.array(hull[i]) - o, np.array(hull[(i + 1) % len(hull)]) - o
            e = b - a
            den = d[0] * e[1] - d[1] * e[0]
            if abs(den) < 1e-12:
                continue
            t = (a[0] * e[1] - a[1] * e[0]) / den
            u = (a[0] * d[1] - a[1] * d[0]) / den
            if t > 0 and -1e-9 <= u <= 1 + 1e-9 and (best is None or t > best):
                best = t
        if best is None:
            raise ValueError("no hull")
        return np.array([o[0] + d[0] * (best + lift), o[1] + d[1] * (best + lift), z])

    def nearest(self, p, core=False):
        """(point, normal) of the closest surface point to p."""
        loc, n, _, _ = (self.core if core else self.bvh).find_nearest(Vector(p))
        return np.array(loc), np.array(n)

    def _worn(self):
        """The static clothes that are still in the file: a garment's helper objects are gone again."""
        out = []
        for obj in self.worn:
            try:
                out += [obj] if obj.name in bpy.data.objects else []
            except ReferenceError:
                pass
        return out

    def dressed(self, worn=None):
        """The figure in what it wears (or in the objects *worn* alone), to lay a garment on: see ``_Outside``."""
        return _Outside(self, self._worn() if worn is None else worn)

    @staticmethod
    def _split_long(mesh, longest):
        """Split the edges of *mesh* over *longest*, so that it can bend. Its shape stays."""
        bm = bmesh.new()
        bm.from_mesh(mesh)
        # A moving collider may have no slivers. But where the two sides of a thin wall are this close, they look opposite
        # ways: that is no sliver, and closed up it would leave faces lying on each other.
        bm.normal_update()
        side = {v: sum((f.normal * f.calc_area() for f in v.link_faces), v.normal * 0.0) for v in bm.verts}
        wall = {v for e in bm.edges if e.calc_length() < 0.0016 and side[e.verts[0]].dot(side[e.verts[1]]) < 0.0 for v in e.verts}
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
        for _ in range(40):
            # A short edge closes up, and the flat triangle over a long edge gives that edge the other way. Neither may put a face
            # on another: an edge closes only where its two ends share no neighbour but the corners of its own faces.
            taken, close, flip = set(), {}, []
            for e in sorted((e for e in bm.edges if e.calc_length() < 0.0008), key=lambda e: e.calc_length()):
                a, b = e.verts
                if e.calc_length() > 0.0001 and (a in wall or b in wall):
                    continue
                rings = [{o.other_vert(v) for o in v.link_edges} for v in (a, b)]
                corners = {v for f in e.link_faces for v in f.verts} - {a, b}
                if rings[0] & rings[1] != corners or a.is_boundary and b.is_boundary and not e.is_boundary or taken & (rings[0] | rings[1]):
                    continue
                taken |= rings[0] | rings[1]
                if a.is_boundary and not b.is_boundary:
                    a, b = b, a                                            # the point on the edge of the cloth stays
                elif a.is_boundary == b.is_boundary:
                    b.co = 0.5 * (a.co + b.co)
                close[a] = b
            for f in bm.faces:
                e = max(f.edges, key=lambda e: e.calc_length())
                if 2.0 * f.calc_area() > 0.0003 * e.calc_length() or len(e.link_faces) != 2 or taken.intersection(f.verts):
                    continue
                a, b = (next(v for v in g.verts if v not in e.verts) for g in e.link_faces)
                if a is b or b in taken or bm.edges.get((a, b)) is not None:
                    continue
                taken.update((a, b, *e.verts))
                flip.append(e)
            if not close and not flip:
                break
            flip = [e for e in flip if bmesh.utils.edge_rotate(e, True) is not None]
            if close:
                bmesh.ops.weld_verts(bm, targetmap=close)
            wall = {v for v in wall if v.is_valid}
        for _ in range(40):
            # at most one edge of a face at a time, the longest first: a triangle falls in two, and none is flat
            taken, edges = set(), []
            for e in sorted((e for e in bm.edges if e.calc_length() > longest), key=lambda e: -e.calc_length()):
                if not any(f in taken for f in e.link_faces):
                    taken.update(e.link_faces)
                    edges.append(e)
            if not edges:
                break
            corners = [(e, [next(v for v in f.verts if v not in e.verts) for f in e.link_faces]) for e in edges]
            for e, others in corners:
                _, middle = bmesh.utils.edge_split(e, e.verts[0], 0.5)
                for other in others:
                    bmesh.utils.face_split(next(f for f in middle.link_faces if other in f.verts), middle, other)
        bm.to_mesh(mesh)
        bm.free()

    @staticmethod
    def _off(tree, points, reach, whole=False):
        """{point: its distance from the surface *tree*, below 0 inside} for those of *points* within *reach* of it or inside;
        with *whole* also the way out. A distance does not jump at an edge, as a height over the nearest face does."""
        out = {}
        for j, p in enumerate(points):
            q, n, _, d = tree.find_nearest(Vector(p), 0.02)
            if q is not None:
                off = Vector(p) - q
                side = 1.0 if off.dot(n) >= 0.0 else -1.0
                if d < reach or side < 0.0:
                    out[j] = (side * d, np.array(off * (side / d) if d > 1e-6 else n)) if whole else side * d
        return out

    def _leg_joints(self):
        """(hip, knee, ankle) of the right leg, from the outlines of the leg."""
        lm = self.landmarks
        k = self.height / BODY_SPECS[self.kind]["height"]
        middle = []
        for z in (lm["knee_z"], lm["ankle_z"]):
            ring = max((np.asarray(c) for c in _loops(self.verts, self.tris, z) if np.mean(np.asarray(c)[:, 0]) > 0.0), key=len)
            middle.append(np.array([*(0.5 * (ring.min(0) + ring.max(0)))[:2], z]))
        return np.array([0.088 * k, 0.005 * k, lm["crotch_z"] + 0.085 * k]), *middle

    def carve(self):
        """Tell the wood of the figure how it lies: every part is turned from its own piece, with the fibres along it, and
        meets the next one in a plane. Four attributes on the corners of the faces, for the material: "wood" is the place in
        the piece (metres, z along the fibres, the heart of the tree at x = y = 0), "wood_far" the same in the piece beyond the
        nearest joint, "wood_joint" the distance to that joint, below 0 on the far side; and "wood_rings", how clearly the
        rings show: less on the face, least where it is cut along a ring and one would spread to a patch. They belong to the figure as built,
        so the grain stays where it is when the figure moves. Points, faces and keys are not touched."""
        lm, tris = self.landmarks, self.tris
        k = self.height / BODY_SPECS[self.kind]["height"]
        hip, knee, ankle = self._leg_joints()
        shoulder, elbow, wrist, hand = (np.asarray(lm[key], float) for key in ("shoulder_r", "elbow_r", "wrist_r", "hand_along_r"))
        x, z = (k * q for q in _BODY_ARMPIT[self.kind])
        upper, fore, palm = _unit(elbow - shoulder), _unit(wrist - elbow), _unit(hand - wrist)
        down, foot = np.array([0.0, 0.0, -1.0]), _unit([0.17, -1.0, -0.22])
        neck = np.array([0.0, 0.0, lm["neck_base_z"] + 0.012 * k])
        jaw = np.array([0.0, 0.0, lm["chin_z"] + 0.016 * k])
        tip = self.verts[(self.verts @ palm - 9.0 * (((self.verts - hand) ** 2).sum(axis=1) > 0.05)).argmax()]
        toe = self.verts[(self.verts @ foot - 9.0 * (self.verts[:, 0] < 0.0) - 3.0 * self.verts[:, 2]).argmax()]
        crown = self.verts[self.verts[:, 2].argmax()]
        # Each part: the joint it hangs on (a point, the way across it), a point of its far end, its fibres (from, to).
        parts = [(neck, _unit([0.0, -0.30, 1.0]), crown, neck, jaw), (jaw, _unit([0.0, -0.25, 1.0]), crown, jaw, crown)]
        for side in (np.array([1.0, 1.0, 1.0]), np.array([-1.0, 1.0, 1.0])):
            parts += [tuple(np.asarray(q) * side for q in part) for part in (
                (np.array([x, 0.0, z]), _unit([1.0, 0.0, -0.10]), tip, shoulder, elbow),
                (elbow, _unit(upper + fore), tip, elbow, wrist), (wrist, _unit(fore + palm), tip, wrist, hand),
                (np.array([0.012 * k, 0.0, lm["crotch_z"]]), _unit([0.60, 0.0, -0.80]), toe, hip, knee),
                (knee, _unit(_unit(knee - hip) + _unit(ankle - knee)), toe, knee, ankle), (ankle, down, toe, ankle, ankle + foot))]
        link = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        part, gap = np.zeros(len(self.verts), int), np.ones((len(tris), 3))
        for number, (at, way, end, *_) in enumerate(parts, 1):
            off = (self.verts - at) @ way
            on = np.zeros(len(self.verts), bool)
            on[((self.verts - end) ** 2).sum(axis=1).argmin()] = True
            open_ = link[(off[link] > 0.0).all(axis=1)]
            while True:                                                    # from its end up to the joint, along the skin
                grown = on.copy()
                grown[open_[on[open_[:, 1]], 0]] = grown[open_[on[open_[:, 0]], 1]] = True
                if (grown == on).all():
                    break
                on = grown
            part[on] = number
            near = on[tris].any(axis=1) & ~on[tris].all(axis=1)            # the faces the joint runs through, and two rows beside them
            for _ in range(2):
                touched = np.zeros(len(self.verts), bool)
                touched[tris[near]] = True
                near = touched[tris].any(axis=1)
            gap[near] = off[tris[near]]
        first = part[tris].max(axis=1)                                     # the parts are numbered outwards
        last = part[tris].min(axis=1)
        frames = []
        for number in range(len(parts) + 1):
            a, b = (np.array([0.0, 0.0, lm["crotch_z"]]), np.array([0.0, 0.0, 1.0 * k + lm["crotch_z"]])) if not number else parts[number - 1][3:]
            turn = 2.399963 * number + 0.9                                 # no two pieces from the same place of the tree
            grain = _unit(_unit(b - a) + 0.045 * np.array([_m.cos(3.0 * turn), _m.sin(3.0 * turn), 0.0]))
            u = _unit(np.cross(grain, (_m.cos(turn), _m.sin(turn), 0.2)))
            heart = (0.045 + 0.02 * _m.sin(5.0 * turn)) * np.array([_m.cos(turn), _m.sin(turn)]) * (1.0 if number else 1.6)
            if number == 2:                                                # the head: the tree's heart far out at its side, so
                u, heart = _unit(np.cross((0.0, 1.0, 0.0), grain)), (0.15, 0.03)      # the front shows long lines and no closed ring
            frames.append((a, np.array([u, np.cross(grain, u), grain]), np.array([*heart, 3.0 * number])))
        mesh = self.obj.data
        for name, which in (("wood", first), ("wood_far", last)):
            at, turn, move = (np.array(q)[which] for q in zip(*frames))
            place = np.einsum("nij,ncj->nci", turn, self.verts[tris] - at[:, None]) + move[:, None]
            layer = mesh.attributes.get(name) or mesh.attributes.new(name, "FLOAT_VECTOR", "CORNER")
            layer.data.foreach_set("vector", place.astype(np.float32).ravel())
            if which is first:
                out = np.einsum("nij,ncj->nci", turn, _smooth_normals(self.verts, tris)[tris])
                along = np.abs((out * place)[..., :2].sum(axis=2)) / np.linalg.norm(place[..., :2], axis=2)      # 1: cut along a ring
        head = first == 2
        rings = np.where(head[:, None], 0.80 - 0.55 * _smoothstep((along - 0.78) / 0.18), 1.0)
        for name, values in (("wood_joint", gap), ("wood_rings", rings)):
            layer = mesh.attributes.get(name) or mesh.attributes.new(name, "FLOAT", "CORNER")
            layer.data.foreach_set("value", values.astype(np.float32).ravel())

    def close_hands(self):
        """Give the figure the point attribute "hand_closed": how far each point moves (in the figure as built, before any
        shape key) when both hands close, fingers straight and together, the thumb under the palm, as a hand goes through a
        cuff. Zero everywhere else. Works before and after ``pose``, and changes neither mesh nor keys."""
        mesh = self.obj.data
        p = np.empty(3 * len(mesh.vertices), np.float32)
        mesh.vertices.foreach_get("co", p)
        p = p.reshape(-1, 3).astype(float)
        layer = mesh.attributes.get("hand_closed") or mesh.attributes.new("hand_closed", "FLOAT_VECTOR", "POINT")
        layer.data.foreach_set("vector", (self._hand_closed(p) - p).astype(np.float32).ravel())
        return layer.name

    def _hand_closed(self, p, thumb=(0.80, 0.55, -0.08, 0.2, 0.3, -1.5), spread=6, ease=4):
        """Where the points *p* of the figure as built go when both hands close. *thumb*: where the thumb points, along the
        hand, across it and towards its back, and how far its root moves that way (centimetres)."""
        wrist, along, back = (np.asarray(self.landmarks[key], float) for key in ("wrist_r", "hand_along_r", "hand_back_r"))
        size = np.linalg.norm(along - wrist)                           # one centimetre of the hand as drafted
        ax = (along - wrist) / size
        out = _unit(back - wrist - ax * ((back - wrist) @ ax))
        ev = np.cross(out, ax)
        ev = ev if ev[1] > 0.0 else -ev                               # to the little finger
        frame = np.array([ax, ev, out])
        out_p = p.copy()
        for side in (1.0, -1.0):
            on = np.flatnonzero(p[:, 0] * side > 0.0)
            h = (p[on] * (side, 1.0, 1.0) - wrist) @ frame.T / size      # along the hand, across it, towards its back
            near = (np.abs(h[:, 1:]).max(axis=1) < 11.0) & (h[:, 0] > 0.0) & (h[:, 0] < 20.0)
            on, h = on[near], h[near]
            new = h.copy()
            number = np.full(len(p), -1)
            number[on] = np.arange(len(on))
            link = number[np.concatenate([self.tris[:, [0, 1]], self.tris[:, [1, 2]], self.tris[:, [2, 0]]])]
            link = link[(link >= 0).all(axis=1)]
            link = np.unique(np.concatenate([link, link[:, ::-1]]), axis=0).T
            # Which points are the thumb's: round its axis, from the root out.
            root, d = np.array([3.2, -2.6, -0.5]), _unit(np.array([0.60, -0.77, -0.28]))
            t = (h - root) @ d
            off = np.linalg.norm(h - root - t[:, None] * d, axis=1)
            own = _smoothstep((t + 0.6) / 2.4) * _smoothstep((2.4 - off) / 0.7) * _smoothstep((-1.9 - h[:, 1]) / 0.9)
            for _ in range(spread):                                # the web gives way evenly: the shares spread along the skin
                own = 0.5 * own + 0.5 * np.bincount(link[0], own[link[1]], len(own)) / np.maximum(np.bincount(link[0], minlength=len(own)), 1)
            # The fingers: each from its bent centre line onto a straight one, beside its neighbour.
            place = -sum(f[3] for f in _BODY_FINGERS)
            line = np.array([f[1] + 0.035 * (k - 1.2) * np.maximum(h[:, 0] - f[0], 0.0) for k, f in enumerate(_BODY_FINGERS)])
            mine = np.abs(line - h[:, 1]).argmin(axis=0)
            for k, (t0, y0, length, r) in enumerate(_BODY_FINGERS):
                target = place + r
                place += 2.0 * r
                turns, steps = np.radians([0, 8, 14, 28, 38, 44, 46]), np.array([0, 0.17, 0.42, 0.55, 0.76, 0.91, 1.0]) * length
                c = [np.array([t0, y0, 0.0])]
                for i in range(1, 7):
                    c.append(c[-1] + _unit(np.array([_m.cos(turns[i]), 0.035 * (k - 1.2), -_m.sin(turns[i])])) * (steps[i] - steps[i - 1]))
                c = np.array(c)
                sel = np.flatnonzero((mine == k) & (h[:, 0] > t0 - 2.0) & (own < 0.5))
                q = h[sel]
                # its place along the centre line, evenly over the joints
                fine = np.linspace(0.0, steps[-1] + 1.0, 60)
                line_p = np.column_stack([np.interp(fine, steps, c[:, i]) for i in range(3)])
                last = c[-1] - c[-2]
                line_p[fine > steps[-1]] = c[-1] + (fine[fine > steps[-1]] - steps[-1])[:, None] * last / np.linalg.norm(last)
                for _ in range(12):
                    line_p[1:-1] = 0.25 * line_p[:-2] + 0.5 * line_p[1:-1] + 0.25 * line_p[2:]
                way = np.gradient(line_p, axis=0)
                way /= np.linalg.norm(way, axis=1)[:, None]
                i = ((q[:, None] - line_p) ** 2).sum(axis=2).argmin(axis=1)
                more = ((q - line_p[i]) * way[i]).sum(axis=1)
                up = np.array([0.0, 0.0, 1.0]) - way[i] * way[i][:, 2:]
                up /= np.linalg.norm(up, axis=1)[:, None]
                rest = q - line_p[i]
                slim = 1.05 * np.interp(fine / steps[-1], (0.0, 0.17, 0.55, 0.76, 0.91), (1.0, 1.0, 0.95, 0.89, 0.86))      # they lie close to the tips
                straight = np.column_stack([t0 + fine[i] + more, target * slim[i] + (rest * np.cross(up, way[i])).sum(axis=1), (rest * up).sum(axis=1)])
                share = _smoothstep((q[:, 0] - t0 + 1.6) / 2.2)[:, None]
                new[sel] = q + share * (straight - q)

            # The thumb: the shortest turn into its place, and down until it lies on the palm.
            goal = _unit(np.asarray(thumb[:3], float))
            axis, angle = np.cross(d, goal), _m.acos(float(d @ goal))
            axis, a, v = _unit(axis), (own * angle)[:, None], new - root
            new = root + v * np.cos(a) + np.cross(axis, v) * np.sin(a) + axis * (v @ axis)[:, None] * (1.0 - np.cos(a))
            new += np.outer(own, thumb[3:])
            web = np.clip(6.0 * own * (1.0 - own), 0.0, 1.0)[:, None]         # and is drawn smooth
            many = np.maximum(np.bincount(link[0], minlength=len(own)), 1)[:, None]
            for _ in range(ease):
                mean = np.column_stack([np.bincount(link[0], new[link[1], i], len(own)) for i in range(3)]) / many
                new += 0.5 * web * (mean - new)
            out_p[on] = (wrist + size * new @ frame) * (side, 1.0, 1.0)
        return out_p

    def _pose_map(self, p, share, arms, stance, more=None, sway=0.0):
        """Where the points *p* (n, 3) of the figure as built go: *share* (0 to 1) of the way into the pose of ``pose``;
        *more*: what a ``_POSES`` entry adds; *sway*: the degrees the chest has turned about the spine at mid-motion,
        or (turned, (bent forward, bent to +x), (bends of the right elbow, of the left), knees, (the right arm forward, the left),
        how far the left arm comes after the right): what the motion does on its way and takes back."""
        more = more or {}
        sway, lean, flex, squat, swing, apart = sway if isinstance(sway, tuple) else (sway, (0.0, 0.0), ((), ()), 0.0, ((), ()), 0.0)
        squat = _m.radians(squat) * _m.sin(_m.pi * share) ** 2
        p = np.asarray(p, float)
        k = self.height / BODY_SPECS[self.kind]["height"]
        lm = self.landmarks
        z = p[:, 2]

        def turn(points, centre, axis, angle, part=1.0):
            """Turn *points* about the line through *centre*, each by its *part* of the angle: no bend loses thickness."""
            a = (np.asarray(part) * np.ones(len(points)) * angle)[:, None]
            v = points - centre
            return centre + v * np.cos(a) + np.cross(axis, v) * np.sin(a) + axis * (v @ axis)[:, None] * (1.0 - np.cos(a))

        def between(a, b):
            """(axis, angle) of the shortest turn from *a* to *b*."""
            c = np.cross(a, b)
            n = np.linalg.norm(c)
            return (c / n if n > 1e-12 else np.array([1.0, 0.0, 0.0])), _m.atan2(n, float(a @ b))
        q, arm = p.copy(), np.zeros(len(p))
        up = np.array([0.0, 0.0, 1.0])
        apex_x, apex_z = _BODY_ARMPIT[self.kind]
        for side, degrees in zip((1.0, -1.0), arms):
            down, back, bend = (share * _m.radians(a) for a in degrees)
            who = 0 if side > 0.0 else 1                           # the left arm a little later
            bend += _m.radians(_there_and_back(flex[who], share, apart, who))
            back += _m.radians(_there_and_back(swing[who], share, apart, who))
            on = p[:, 0] * side > 0.0
            r = p[on] * (side, 1.0, 1.0)
            # what belongs to the arm: beyond a line that rises through the armpit to the top of the shoulder, and
            # falls between arm and chest
            h = r[:, 2] - apex_z * k
            edge = apex_x * k - 0.18 * np.clip(h, 0.0, 0.15 * k) - 0.23 * np.minimum(h, 0.0)
            arm[on] = own = _smoothstep(0.5 + (r[:, 0] - edge) / (0.095 * k)) * _smoothstep(3.0 - h / (0.10 * k))   # not the head
            joint = np.array([apex_x + 0.018, 0.0, apex_z + 0.078]) * k
            elbow = lm["elbow_r"]
            fore, upper = _unit(lm["wrist_r"] - elbow), _unit(elbow - joint)
            along = (r - elbow) @ _unit(fore + upper)
            # the hand hangs: it drops from the wrist, and the fingers curl a little towards the thigh
            wrist = lm["wrist_r"]
            reach = np.linalg.norm(lm["hand_tip_r"] - wrist)
            across = _unit(np.array([0.0, 1.0, 0.0]) - fore * fore[1])     # from the thumb's side to the little finger's
            flat, far, s = np.cross(fore, across), (r - wrist) @ fore / reach, r
            folds = ((0.76, 0.16, across, 16.0), (0.56, 0.18, across, 13.0), (0.0, 0.35, flat, 15.0))
            fingers = own
            if more:                                               # a hand at rest: the thumb lies beside the palm, the little finger is bent most
                inch = reach / 16.5
                beside = (r - wrist) @ across / inch
                thumb = own * _smoothstep((-beside - 2.5) / 2.6) * _smoothstep((far - 0.10) / 0.10)
                root = wrist + (3.2 * fore - 2.6 * across) * inch
                s = turn(turn(s, root, flat, share * _m.radians(21.0), thumb), root, fore, share * _m.radians(18.0), thumb)
                fingers = own * np.clip(1.0 + 0.05 * beside, 0.8, 1.2) * (1.0 - thumb)
                folds = ((0.76, 0.16, across, 24.0), (0.56, 0.18, across, 20.0), (0.0, 0.35, flat, 12.0), (0.0, 0.35, across, 5.0))
            for at, soft, axis, degrees in folds:
                s = turn(s, wrist + at * reach * fore, axis, share * _m.radians(degrees), (fingers if at else own) * _smoothstep(0.5 + (far - at) / soft))
            if more:                                               # the forearm rolls, and the back of the hand comes to the front
                s = turn(s, wrist, fore, share * _m.radians(more["roll"]), own * _smoothstep((r - elbow) @ fore / np.linalg.norm(wrist - elbow)))
            s = turn(s, elbow, _unit(np.cross(fore, (-0.45, -1.0, 0.0))), bend, own * _smoothstep(0.5 + along / (0.16 * k)))
            s = turn(s, joint, _unit(np.cross(upper, (0.0, 0.0, -1.0))), down, own)
            q[on] = turn(s, joint, np.array([-1.0, 0.0, 0.0]), back, own) * (side, 1.0, 1.0)
        sway *= _m.sin(_m.pi * share) ** 2                          # there and back: the end of the motion knows nothing of it
        if sway:                                                   # the chest turns, shoulders, arms and head with it
            loin = lm["waist_z"] + 0.03 * k
            q = turn(q, np.array([0.0, 0.01 * k, 0.0]), up, _m.radians(sway), np.maximum(arm, _smoothstep((z - loin) / (lm["armpit_z"] - loin))))
        if any(lean):                                              # and bows at the waist, forward and to the side
            loin, part = np.array([0.0, 0.0, lm["waist_z"] + 0.03 * k]), _m.sin(_m.pi * share) ** 2
            reach = np.maximum(arm, _smoothstep(0.5 + (z - loin[2]) / (0.26 * k)))
            for axis, degrees in ((np.array([1.0, 0.0, 0.0]), lean[0]), (np.array([0.0, 1.0, 0.0]), lean[1])):
                if degrees:
                    q = turn(q, loin, axis, part * _m.radians(degrees), reach)
        if not stance:
            return q
        # Contrapposto: the hip over the leg that carries (the side of *stance*) goes up and out, the shoulders lean the
        # other way, and the free knee gives. The feet stay where they are.
        on = 1.0 if stance > 0.0 else -1.0
        tilt = -on * share * _m.radians(abs(stance))                       # about +y, which takes +z to +x
        ahead = np.array([0.0, 1.0, 0.0])
        hip, knee, ankle = self._leg_joints()
        if more:                                                   # the face turns a little to the side of the free leg
            base = np.array([0.0, 0.015 * k, 0.0])
            q = turn(q, base, up, share * _m.radians(-on * more["head"]), (1.0 - arm) * _smoothstep((z - lm["neck_base_z"]) / (lm["chin_z"] - lm["neck_base_z"] + 0.02 * k)))
        waist, neck = np.array([0.0, 0.0, lm["waist_z"] + 0.03 * k]), np.array([0.0, 0.0, lm["neck_base_z"] + 0.03 * k])
        q = turn(q, neck, ahead, 0.5 * tilt, (1.0 - arm) * _smoothstep(0.5 + (z - neck[2]) / (0.10 * k)))
        chest = np.maximum(arm, _smoothstep(0.5 + (z - waist[2]) / (0.26 * k)))
        q = turn(q, waist, ahead, -1.6 * tilt, chest)
        middle = np.array([0.0, 0.0, hip[2]])
        out = np.array([on * share * 0.006 * k * abs(stance), 0.0, 0.0])
        if more:                                                   # the hips over the carrying foot, turned to the free side; the chest turns back
            out = share * np.array([on * more["over"] * ankle[0], -more["ahead"] * k, 0.0])
            q = turn(q, waist, up, share * on * _m.radians(1.5 * more["yaw"]), chest)

        def pelvis(points, drop):
            points = turn(points, middle, ahead, tilt)
            if more:
                points = turn(points, middle, up, -share * on * _m.radians(more["yaw"]))
            return points + out - (0.0, 0.0, drop)
        h, a = hip * (on, 1.0, 1.0), ankle * (on, 1.0, 1.0)
        # the carrying leg keeps its length: that sets the height of the pelvis
        x = pelvis(h[None], 0.0)[0]
        drop = x[2] - a[2] - _m.sqrt(((h - a) ** 2).sum() - ((x - a)[:2] ** 2).sum())
        trunk = pelvis(q, drop)
        q, legs = trunk.copy(), []
        for side in (1.0, -1.0):
            mine = p[:, 0] * side > 0.0
            h, c, a = (j * (side, 1.0, 1.0) for j in (hip, knee, ankle))
            high = pelvis(h[None], drop)[0]
            l1, l2, d = np.linalg.norm(h - c), np.linalg.norm(c - a), np.linalg.norm(high - a)
            goal, yaw = a, 0.0
            if more:                                               # the feet turn out, and the free one stands a little ahead
                yaw = share * side * _m.radians(more["feet"][0 if side == on else 1])
                if side != on:
                    goal = a + share * k * np.array([side, 1.0, 0.0]) * (*more["step"], 0.0)
                d = np.linalg.norm(high - goal)
            line = (high - goal) / d
            rest = _unit(h - a)
            bow = (c - a) - rest * ((c - a) @ rest)
            at = (l2 * l2 - l1 * l1 + d * d) / (2.0 * d)
            way = (_unit(bow) if np.linalg.norm(bow) > 1e-6 else np.array([0.0, -1.0, 0.0])) * (1.0 - share) + share * np.array([0.22 * side, -1.0, 0.0])
            if side == on:
                way = bow if np.linalg.norm(bow) > 1e-6 else way
            way = _unit(way - line * (way @ line))
            if yaw:
                way = turn(way[None], np.zeros(3), up, yaw)[0]
                way = _unit(way - line * (way @ line))
            bent = goal + line * at + way * _m.sqrt(max(l2 * l2 - at * at, 0.0))
            s_axis, s_angle = between(c - a, bent - goal)
            t_axis, t_angle = between(h - c, turn((high - bent)[None], np.zeros(3), s_axis, -s_angle)[0])
            r = p[mine]
            if yaw:                                                # the whole leg turns, from the hip down
                low = np.clip((r[:, 2] - a[2]) / (h[2] - a[2]), 0.0, 1.0)[:, None]
                r = turn(r, a + (h - a) * low, up, yaw, 1.0 - _smoothstep((r[:, 2] - c[2]) / (h[2] - 0.10 * k - c[2])))
            leg = turn(r, c, t_axis, t_angle, _smoothstep(0.5 + (r[:, 2] - c[2]) / (0.15 * k)))
            leg = turn(leg, a, s_axis, s_angle, _smoothstep((r[:, 2] - 0.045 * k) / (0.10 * k))) + (goal - a)
            fold = lm["crotch_z"] - 0.08 * k + 0.95 * r[:, 0] * side       # the groin, up and out from the crotch
            own = ((1.0 - arm[mine]) * _smoothstep(0.5 + (fold - r[:, 2]) / (0.16 * k)))[:, None]
            q[mine] = trunk[mine] * (1.0 - own) + leg * own
            if squat:                                              # a deep bend folds the groin in a wider curve: cloth must find room in it
                wide = (1.0 - arm[mine]) * _smoothstep(0.5 + (fold - r[:, 2]) / (_FOLD * k))
                own = own + (wide[:, None] - own) * _smoothstep((r[:, 0] * side) / (0.06 * k))[:, None]
            legs.append((mine, own[:, 0], high, bent, goal, yaw, side))
        if not squat:
            return q
        # Both knees bend: the hips sink and go back a little, the trunk leans forward over the feet, and the feet stay.
        side_on = np.array([1.0, 0.0, 0.0])
        shin, thigh, pitch = 0.42 * squat, 0.58 * squat, 0.28 * squat
        _, _, high, bent, goal, _, _ = next(one for one in legs if one[-1] == on)
        l1, l2 = np.linalg.norm(high - bent), np.linalg.norm(bent - goal)
        sink = np.array([0.0, l1 * _m.sin(thigh) - l2 * _m.sin(shin), l1 * (_m.cos(thigh) - 1.0) + l2 * (_m.cos(shin) - 1.0)])
        seat = 0.5 * (legs[0][2] + legs[1][2])

        def lower(points):
            return turn(points, seat, side_on, pitch) + sink

        def matrix(axis, angle):
            return turn(np.eye(3), np.zeros(3), axis, angle).T
        down = lower(q)
        for mine, own, high, bent, goal, yaw, side in legs:
            r, x = p[mine], lower(high[None])[0]
            l1, l2, d = np.linalg.norm(high - bent), np.linalg.norm(bent - goal), np.linalg.norm(x - goal)
            line = (x - goal) / d
            old = _unit(high - goal)
            way = (bent - goal) - old * ((bent - goal) @ old) + 0.25 * k * squat * np.array([_m.sin(yaw), -_m.cos(yaw), 0.0])      # over the toes
            way = _unit(way - line * (way @ line))
            at = (l2 * l2 - l1 * l1 + d * d) / (2.0 * d)
            new = goal + line * at + way * _m.sqrt(max(l2 * l2 - at * at, 0.0))
            h_axis, h_angle = between(_unit(bent - high), _unit(matrix(side_on, -pitch) @ (new - x)))   # the thigh, seen from the pelvis
            carried = matrix(side_on, pitch) @ matrix(h_axis, h_angle)
            c_axis, c_angle = between(_unit(goal - bent), _unit(carried.T @ (goal - new)))              # the shin, seen from the thigh
            back = (carried @ matrix(c_axis, c_angle)).T                                                 # the foot stays level
            a_angle = _m.acos(min(max((np.trace(back) - 1.0) / 2.0, -1.0), 1.0))
            a_axis = _unit(np.array([back[2, 1] - back[1, 2], back[0, 2] - back[2, 0], back[1, 0] - back[0, 1]])) if a_angle > 1e-9 else side_on
            leg = turn(q[mine], goal, a_axis, a_angle, 1.0 - _smoothstep((r[:, 2] - 0.045 * k) / (0.10 * k)))
            leg = turn(leg, bent, c_axis, c_angle, _smoothstep(0.5 + (knee[2] - r[:, 2]) / (0.15 * k)))
            down[mine] = lower(turn(leg, high, h_axis, h_angle, own))
        return down

    def pose(self, begin=30, frames=40, arms=None, stance=None, keys=12, trimmings=(), kind="relaxed", turn=0.0,
             bend=0.0, flex=0.0, crouch=0.0, step=None, ahead=None, over=None, yaw=None, reach=0.0, apart=0.08):
        """Let the figure, and everything it wears, move from the A-pose into a relaxed stand: still until frame
        *begin*, then *frames* frames of motion, then still. *arms*: for the right and the left one, the degrees the
        upper arm comes down, comes forward, and the elbow bends. *stance*: the tilt of the hips in degrees, the weight on the
        figure's side of +x (negative: the other leg; 0: the legs and the trunk stay). The motion is a shape key sequence: the solver takes it
        after Capture Deformation (``solver.recapture_all_deformations(wait=True)``). Call it last, when all is put on.
        *trimmings*: other objects that lie on the figure and are only seen, such as a button on a pinned band; what
        is pinned to the figure takes its motion from ``carried``. *kind*: "relaxed", or "stand": the weight on one leg, the
        free one bent and a little ahead, the feet turned out, the arms closer and the head turned. It sets *arms* and
        *stance* where they are None. *turn*: the degrees the chest turns about the spine and back during the motion, shoulders,
        arms and head with it, so that the cloth of the front is moved too; the end of the motion is the same. *bend*: the degrees it bows
        at the waist on the way, forward, or (forward, to the side of +x). *flex*: the degrees the elbows close on the way, more than they
        do in the end, for (right, left) or one number for both, the left then a tenth less; a list of these is that many bends one
        after the other, with three quarters of the way back between two. *reach*: the degrees the upper arms swing
        forward on the way, given like *flex*. *apart*: how much later the left arm moves than the right, as a share of the motion. *crouch*: the degrees both
        knees bend on the way, the feet staying where they are; it needs a *stance*. All of these wear a garment in: allow
        90 frames or more, and 50 for each bend of a list. *step*, *ahead*, *over*, *yaw*: another "stand": where the free foot goes, outward and to the front (-y), and
        how far the hips come forward, both as shares of a figure of standard height, in metres; how far the hips go over the carrying foot
        (1: right above it); the degrees they turn."""
        more = dict(_POSES[kind])
        more.update(more.pop(self.kind, {}))
        for key, value, low, high in (("step", step, *_STAND["step"]), ("ahead", ahead, *_STAND["ahead"]), ("over", over, *_STAND["over"]), ("yaw", yaw, *_STAND["yaw"])):
            if value is None:
                continue
            if kind != "stand":
                raise ValueError(f"{key} belongs to kind=\"stand\", not to {kind!r}")
            if not all(a <= b <= c for a, b, c in zip(np.atleast_1d(low), np.atleast_1d(value), np.atleast_1d(high))) or np.shape(value) != np.shape(low):
                raise ValueError(f"{key} must lie between {low} and {high}, got {value!r}")
            more[key] = value
        lean = tuple(map(float, bend)) if np.ndim(bend) else (float(bend), 0.0)
        def sides(value):
            """((the right arm's bends), (the left one's)) of a number, a pair or a list of them."""
            pairs = [tuple(map(float, v)) if np.ndim(v) else (float(v), 0.9 * float(v)) for v in (value if isinstance(value, list) else [value])]
            if not pairs or any(len(v) != 2 for v in pairs):
                raise ValueError(f"expected a number, (right, left) or a list of them, got {value!r}")
            return tuple(zip(*pairs))
        close, swing = sides(flex), sides(reach)
        checks = [("bend", lean, (-10.0, -15.0), (15.0, 15.0)), ("crouch", (float(crouch),), (0.0,), (75.0,)), ("apart", (float(apart),), (0.0,), (0.3,))]
        checks += [("flex", v, (0.0, 0.0), (90.0, 90.0)) for v in zip(*close)] + [("reach", v, (0.0, 0.0), (60.0, 60.0)) for v in zip(*swing)]
        for name, values, low, high in checks:
            if len(values) != len(low) or not all(a <= b <= c for a, b, c in zip(low, values, high)):
                raise ValueError(f"{name} must lie between {low} and {high}, got {values!r}")
        if crouch and stance == 0.0:
            raise ValueError("crouch needs a stance: with stance=0 the legs stay")
        most = max(max(v) * len(v) for v in close + swing)
        if any(lean) or most or crouch:
            turn = (turn, lean, close, float(crouch), swing, float(apart))
            keys = max(keys, _m.ceil(max(*map(abs, lean), most, crouch) / 2.4))           # between two keys the points go straight: no limb may shrink
        arms, stance = more.pop("arms") if arms is None else arms, more.pop("stance") if stance is None else stance
        more = {key: value for key, value in more.items() if key not in ("arms", "stance")}
        times = np.linspace(0.0, 1.0, keys + 1)
        shares = times ** 3 * (times * (6.0 * times - 15.0) + 10.0)
        flesh = [BVHTree.FromPolygons(self._pose_map(self.verts, e, arms, stance, more, turn).tolist(),
                                      self.tris.tolist()) for e in shares]
        for obj in (self.obj, *(o for o in self._worn() if o not in trimmings), *trimmings):
            mesh = obj.data
            ours = obj in trimmings

            def points():
                p = np.empty(3 * len(mesh.vertices), np.float32)
                mesh.vertices.foreach_get("co", p)
                return p.reshape(-1, 3).astype(float)
            p = points()
            if np.abs(self._pose_map(p, 1.0, arms, stance, more, turn) - p).max() < 1e-6:
                continue                                                   # shoes, when only the arms move
            if obj is not self.obj and not ours:
                self._split_long(mesh, 0.018)
                p = points()
            near = None if obj is self.obj or ours else self._off(flesh[0], p, 0.004)      # how far off the skin the cloth lies
            for i, e in enumerate(shares):
                key = obj.shape_key_add(name="A-pose" if i == 0 else f"Pose {i}", from_mix=False)
                key.interpolation = "KEY_LINEAR"
                if i:
                    moved = self._pose_map(p, e, arms, stance, more, turn)
                    if near is not None:                                   # and stays, where a bend draws the skin together
                        for j, (far, out) in self._off(flesh[i], moved, 0.004, True).items():
                            short = near.get(j, 0.004) - far
                            if short > 1e-5:                                # by what is missing, straight out: nothing else moves
                                moved[j] += out * short
                    key.data.foreach_set("co", moved.astype(np.float32).ravel())
            keys_ = mesh.shape_keys
            keys_.use_relative = False
            for frame, i in ((begin, 0), (begin + frames, -1)):
                keys_.eval_time = keys_.key_blocks[i].frame
                keys_.keyframe_insert("eval_time", frame=frame)
            for curve in _curves(keys_):
                for point in curve.keyframe_points:
                    point.interpolation = "LINEAR"
        self.end_frame = begin + frames
        self._motion = (begin, frames, shares, arms, stance, more, turn)

    def carried(self, points, start=1):
        """The *points* (n, 3), given as they lie on the figure as built, at every frame from *start* to the end of its
        motion: (frames, n, 3), for ``pin.set_animation`` of what is pinned to the figure."""
        begin, frames, shares, arms, stance, more, turn = self._motion
        poses = np.array([self._pose_map(points, e, arms, stance, more, turn) for e in shares])
        out = []
        for frame in range(start, begin + frames + 1):
            t = min(max((frame - begin) / frames, 0.0), 1.0) * (len(shares) - 1)
            i = min(int(t), len(shares) - 2)
            out.append(poses[i] + (t - i) * (poses[i + 1] - poses[i]))
        return np.array(out)


_FOLD = 0.28                                                    # how high the band is, in metres, in which a knee bend folds the groin


def _there_and_back(bends, share, apart, late):
    """The degrees of *bends*, one after the other, at the *share* of the motion: 0 at both ends. *late*: 0 for the arm that
    starts, 1 for the one that comes *apart* later."""
    if not any(bends):
        return 0.0
    if len(bends) == 1:
        return bends[0] * _m.sin(_m.pi * min(max((share - apart * late) / (1.0 - apart), 0.0), 1.0)) ** 2
    low, high = 0.0, 1.0                                        # the time of this share: several bends keep an even pace
    for _ in range(40):
        t = 0.5 * (low + high)
        low, high = (t, high) if t ** 3 * (t * (6.0 * t - 15.0) + 10.0) < share else (low, t)
    stops = [0.0]
    for i, b in enumerate(bends):
        stops += [b, 0.25 * min(b, bends[i + 1]) if i + 1 < len(bends) else 0.0]
    t = min(max((low - apart * late) / (1.0 - apart), 0.0), 1.0) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    return stops[i] + (stops[i + 1] - stops[i]) * 0.5 * (1.0 - _m.cos(_m.pi * (t - i)))


class _Outside:
    """The outside of a dressed figure. ``nearest(p)`` gives (where, way): the last surface on the way out of the skin
    through *p*, and that way, so ``(p - where) @ way`` is how far *p* lies outside all that is worn, negative under
    it. It does not ask for the nearest surface: beside the edge of a collar's leaf that is the edge, or the leaf from below."""

    def __init__(self, body, worn, reach=0.05):
        self.skin, self.reach = body.bvh, reach
        verts, tris = [np.asarray(body.verts, float)], [np.asarray(body.tris, int)]
        base = len(verts[0])
        for obj in worn:
            mesh = obj.data
            mesh.calc_loop_triangles()
            v, t = np.empty(3 * len(mesh.vertices), np.float32), np.empty(3 * len(mesh.loop_triangles), np.int32)
            mesh.vertices.foreach_get("co", v)
            mesh.loop_triangles.foreach_get("vertices", t)
            verts.append(v.reshape(-1, 3).astype(float))
            tris.append(t.reshape(-1, 3) + base)
            base += len(verts[-1])
        self.verts, self.tris, self.count = np.concatenate(verts), np.concatenate(tris), len(body.tris)
        self.tree = BVHTree.FromPolygons(self.verts.tolist(), self.tris.tolist())
        self.normals = _smooth_normals(np.asarray(body.verts, float), np.asarray(body.tris, int), iters=0)

    def _way(self, p):
        """The nearest point of the skin, and the way out there: blended over the triangle, so that it turns evenly."""
        q, own, k, _ = self.skin.find_nearest(Vector(p))
        tri = self.tris[k]
        a, u, v = self.verts[tri[0]], self.verts[tri[1]] - self.verts[tri[0]], self.verts[tri[2]] - self.verts[tri[0]]
        w = np.array(q) - a
        uu, uv, vv, wu, wv = u @ u, u @ v, v @ v, w @ u, w @ v
        det = max(uu * vv - uv * uv, 1e-18)
        s, t = np.clip((vv * wu - uv * wv) / det, 0.0, 1.0), np.clip((uu * wv - uv * wu) / det, 0.0, 1.0)
        n = (1.0 - s - t) * self.normals[tri[0]] + s * self.normals[tri[1]] + t * self.normals[tri[2]]
        n = n / max(np.linalg.norm(n), 1e-12)
        way = np.asarray(p, float) - np.array(q)
        far = np.linalg.norm(way)
        # Off the skin the way goes through p. Close to it, and under it, it is the skin's own.
        share = _smoothstep((float(way @ n) - 0.001) / 0.002)
        n = (1.0 - share) * n + share * way / max(far, 1e-12)
        return np.array(q), n / max(np.linalg.norm(n), 1e-12)

    def nearest(self, p):
        q, way = self._way(p)
        last, at = q, 1e-5
        while at < self.reach:
            hit, normal, k, far = self.tree.ray_cast(Vector(q + at * way), Vector(way), self.reach - at)
            if hit is None or k < self.count and at + far > 0.001:                # nothing more, or the skin of another limb
                break
            at += far
            spot = q + at * way
            if k >= self.count and self.skin.find_nearest(Vector(spot))[3] > 0.5 * at - 0.001:      # else it lies nearer to
                last = spot                                      # another part of the figure: the sleeve of the arm beside
            at += 1e-5
        return last, way


def body_material(obj, tone="beech", name="Body"):
    """A figure of wood (``tone="beech"`` or ``"maple"``; the grain needs ``Body.carve``), of matt clay (``"clay"``), or in a
    skin tone (``"skin"``)."""
    mat = trimming(name, "wood" if tone in ("beech", "maple") else "figure", (0.60, 0.33, 0.22) if tone == "skin" else tone)
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat


def _late():
    """Import what only Blender has when the first body is built, so a script can be imported without it."""
    global bmesh, Vector, BVHTree
    if bmesh is None:
        import bmesh as _bmesh
        from mathutils import Vector as _Vector
        from mathutils.bvhtree import BVHTree as _BVHTree
        bmesh, Vector, BVHTree = _bmesh, _Vector, _BVHTree


def _seat_fill(verts, tris, crotch, height):
    """The function that moves the points of the back out over the hollow between the buttocks."""
    k = height / 1.79
    surface = BVHTree.FromPolygons(verts.tolist(), tris.tolist())
    xs, zs = np.linspace(-0.15, 0.15, 121) * k, np.linspace(crotch - 0.02 * k, crotch + 0.34 * k, 73)
    back = np.zeros((len(zs), len(xs)))
    for i, z in enumerate(zs):
        for j, x in enumerate(xs):
            hit = surface.ray_cast(Vector((x, 0.5, z)), Vector((0.0, -1.0, 0.0)))[0]
            back[i, j] = hit[1] if hit is not None else -1.0
    deep = np.zeros_like(back)
    for i, y in enumerate(back):                                 # straight across, from one buttock to the other
        keep = []
        for j in range(len(xs)):
            while len(keep) > 1 and (y[keep[-1]] - y[keep[-2]]) * (xs[j] - xs[keep[-2]]) <= (y[j] - y[keep[-2]]) * (xs[keep[-1]] - xs[keep[-2]]):
                keep.pop()
            keep.append(j)
        deep[i] = np.interp(xs, xs[keep], y[keep]) - y
    deep *= 1.0 - _smoothstep((np.abs(xs) / k - 0.085) / 0.03)   # only between them
    deep *= (_smoothstep((zs - crotch) / (0.075 * k)) * (1.0 - _smoothstep((zs - crotch - 0.20 * k) / (0.07 * k))))[:, None]
    for _ in range(6):
        deep[:, 1:-1] = 0.25 * deep[:, :-2] + 0.5 * deep[:, 1:-1] + 0.25 * deep[:, 2:]
        deep[1:-1] = 0.25 * deep[:-2] + 0.5 * deep[1:-1] + 0.25 * deep[2:]

    def fill(points):
        out = points.copy()
        a, b = np.interp(points[:, 0], xs, np.arange(len(xs))), np.interp(points[:, 2], zs, np.arange(len(zs)))
        j, i = np.minimum(a.astype(int), len(xs) - 2), np.minimum(b.astype(int), len(zs) - 2)
        a, b = a - j, b - i
        at = lambda f: (1 - b) * ((1 - a) * f[i, j] + a * f[i, j + 1]) + b * ((1 - a) * f[i + 1, j] + a * f[i + 1, j + 1])
        out[:, 1] += at(deep) * _smoothstep((points[:, 1] - at(back) + 0.03) / 0.02)      # the back alone, not the front
        return out
    return fill


def _plain_head(verts, tris, kind, scale):
    """The function that turns the head into a plain egg, without a face: (points, their triangles) -> the points. Each point
    moves along its ray from the middle of the head, then the points spread evenly. The joint under the head, and all
    below it, stays."""
    lm = _BODY_LANDMARKS[kind]
    # half width, half depth, how far it leans forward to the chin, how far it would go on below the joint, how much narrower there
    wide, deep, lean, low, thin = (0.076, 0.098, 0.20, 1.40, 0.05) if kind == "female" else (0.083, 0.1065, 0.15, 1.50, 0.05)
    top, jaw = verts[:, 2].max() / scale, lm["chin_z"] + 0.016
    middle = np.array([0.0, 0.0, top - 0.46 * (top - jaw)])
    up = _unit([0.0, -0.25, 1.0])

    def egg(way):
        """How far the egg reaches from its middle in the directions *way*."""
        near, far = np.zeros(len(way)), np.full(len(way), 0.3)
        for _ in range(40):
            r = 0.5 * (near + far)
            q = way * r[:, None]
            high = np.where(q[:, 2] > 0.0, q[:, 2] / (top - middle[2]), q[:, 2] / (low * (middle[2] - jaw)))
            slim = 1.0 + thin * np.clip(high, -1.0, 0.0)                    # a little narrower to the chin
            out = (q[:, 0] / (wide * slim)) ** 2 + ((q[:, 1] + lean * np.maximum(-q[:, 2], 0.0) ** 2 / 0.12) / (deep * slim)) ** 2 + high ** 2 > 1.0
            near, far = np.where(out, near, r), np.where(out, r, far)
        return near

    def polar(way):
        return np.arctan2(way[:, 0], -way[:, 1]), np.arccos(np.clip(-way[:, 2], -1.0, 1.0))      # round the head, and up from below

    # The ring where the head meets the joint: the egg runs into it.
    p = verts / scale
    off = (p - [0.0, 0.0, jaw]) @ up
    ends = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    ends = ends[(off[ends[:, 0]] <= 0.0) & (off[ends[:, 1]] > 0.0)]
    t = off[ends[:, 0]] / (off[ends[:, 0]] - off[ends[:, 1]])
    ring = p[ends[:, 0]] + t[:, None] * (p[ends[:, 1]] - p[ends[:, 0]]) - middle
    reach = np.linalg.norm(ring, axis=1)
    ring /= reach[:, None]
    turn, rise = polar(ring)
    order = np.argsort(turn)
    turn, rise, miss = turn[order], rise[order], (reach - egg(ring))[order]

    def surface(way):
        """The point of the new head in each direction."""
        a, b = polar(way)
        above = b - np.interp(a, turn, rise, period=2.0 * _m.pi)
        return way * (egg(way) + np.interp(a, turn, miss, period=2.0 * _m.pi) * (1.0 - _smoothstep(above / 1.5)))[:, None]

    def head(points, faces):
        q = points / scale
        far = (q - [0.0, 0.0, jaw]) @ up
        on = far > 0.0
        free = _smoothstep(far[on] / 0.010)[:, None]                       # close to the joint, whose far side stays, the points keep their place
        way = q - middle
        way /= np.linalg.norm(way, axis=1)[:, None]
        q[on] += free * (middle + surface(way[on]) - q[on])
        link = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        link = np.concatenate([link, link[:, ::-1]])
        link = link[on[link[:, 0]]]
        count = np.maximum(np.bincount(link[:, 0], minlength=len(q)), 1)[:, None]
        for _ in range(60):                                                # where the face was, the points stood close
            mean = np.column_stack([np.bincount(link[:, 0], q[link[:, 1], i], len(q)) for i in range(3)]) / count
            way = 0.5 * (q + mean)[on] - middle
            q[on] += free * (middle + surface(way / np.linalg.norm(way, axis=1)[:, None]) - q[on])
        for _ in range(60):                                                # a face still turned over (the root of an ear): its points go between their neighbours
            a, b, c = (q[faces[:, k]] for k in range(3))
            n = np.cross(b - a, c - a)
            slant = (n * (a + b + c - 3.0 * middle)).sum(axis=1) / (np.linalg.norm(n, axis=1) * np.linalg.norm(a + b + c - 3.0 * middle, axis=1) + 1e-30)
            here = np.zeros(len(q), bool)
            here[faces[on[faces].any(axis=1) & (slant < 0.25)]] = True
            here &= on
            if not here.any():
                break
            mean = np.column_stack([np.bincount(link[:, 0], q[link[:, 1], i], len(q)) for i in range(3)]) / count
            q[here] = 0.5 * (q + mean)[here]
        return np.where(on[:, None], q * scale, points)
    return head


def _worn(shoes, ball, middle, scale):
    """Tells the leather where the foot bends, for its creases: an attribute "shoe" on the points, metres behind the ball of
    the foot, across from the *middle* of the shoe (the left one counted from 1), and up. The shoes keep their shape."""
    p = np.array([v.co[:] for v in shoes.data.vertices])
    q = np.column_stack([np.abs(p[:, 0]) - middle, p[:, 1] - ball, p[:, 2]]) / scale
    q[:, 0] += p[:, 0] > 0.0
    mark = shoes.data.attributes.new("shoe", "FLOAT_VECTOR", "POINT")
    mark.data.foreach_set("vector", q.astype(np.float32).ravel())


def build_body(kind="female", height=None, res=0.005, max_tris=40000, tone="beech", name="Body", collection=None,
               timing=None, bridged_seat=False):
    """Build the figure and link it into *collection* (the scene collection by default).

    kind    "female" (1.69 m: bust 87, waist 68, hip 98 cm) or "male" (1.79 m: chest 93, waist 82, hip 104)
    height  scale the whole figure to this height in metres
    res     kept for the callers of the older generator; it has no effect
    bridged_seat  the seat as underwear shapes it: the back goes straight over the hollow between the buttocks, so
            trousers do not sink into it; down to the crotch it fades out
    """
    _late()
    t0 = _time.time()
    cage, quads, limbs = _body_cage(kind)
    verts, tris = _body_skin(cage, quads, max_tris)
    cage, quads, _ = _body_cage(kind, arms=False)
    cv, ctris = _body_skin(cage, quads)
    verts[:, 2] = np.maximum(verts[:, 2], 0.0)                             # a flat sole
    cv[:, 2] = np.maximum(cv[:, 2], 0.0)
    base = float(verts[:, 2].max())
    scale = (height or BODY_SPECS[kind]["height"]) / base
    verts, cv = verts * scale, cv * scale
    if bridged_seat:
        fill = _seat_fill(verts, tris, _BODY_LANDMARKS[kind]["crotch_z"] * scale, base * scale)
        verts, cv = fill(verts), fill(cv)
    seen = _plain_head(verts, tris, kind, scale)(verts, tris)
    mesh = _make_mesh(name, seen, tris)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    lm = {k: float(q) * scale for k, q in _BODY_LANDMARKS[kind].items()}
    lm["crown_z"] = base * scale
    joints = dict({k: np.asarray(q) * 0.01 for k, q in limbs.items()},
                  shoulder_r=np.array([_BODY_LANDMARKS[kind]["shoulder_x"], 0.0, _BODY_LANDMARKS[kind]["shoulder_z"]]))
    for key, p in joints.items():
        lm[key] = p * scale
        lm[key[:-1] + "l"] = p * scale * np.array([-1.0, 1.0, 1.0])
    body = Body(obj, verts, tris, cv, ctris, lm, kind, base * scale)
    body.verts = seen                                                      # the clothes are cut on the surface as it was before its head
    body.spec = dict(BODY_SPECS[kind], height=base)
    if tone in ("beech", "maple"):
        body.carve()
    if tone:
        body_material(obj, tone)
    if timing is not None:
        timing["build_s"] = _time.time() - t0
    return body
# --- body:end ---


# --- studio:begin (generated from studio.py by splice.py; edit it there) ---

STUDIO = ("Studio", "Studio Floor", "Studio Key", "Studio Fill", "Studio Rim", "Studio Backdrop", "Studio Edge", "Studio Hero",
          "Studio Camera", "Studio Upper", "Studio Lower", "Studio Close-up")
STUDIO_AZ, STUDIO_EL, STUDIO_BOX, STUDIO_CLOUD = 76.0, 42.0, 0.55, 0.025      # the key: degrees to the side, degrees up, metres; tone of the paper
STUDIO_KEY, STUDIO_FILL, STUDIO_RIM, STUDIO_WALL = 405.0, 60.0, 30.0, 64.0      # watts
STUDIO_FILL_DARK = 220.0                                               # the fill for dark cloth, watts
STUDIO_SCUFF, STUDIO_GRAIN, STUDIO_SOFT = 0.04, 0.022, 0.35                         # marks on the paper; the camera's grain and softness
STUDIO_PAPER = 0.17                                                    # how much light the paper gives back


def _studio_paper():
    """Matt grey paper: a faint cloudiness as of a sheet that has been walked on, a fine tooth, long shallow waves."""
    paper = bpy.data.materials.get("Studio Paper") or bpy.data.materials.new("Studio Paper")
    paper.use_nodes = True
    nodes, link = paper.node_tree.nodes, paper.node_tree.links.new
    shader = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    for node in [n for n in nodes if n.type not in ("BSDF_PRINCIPLED", "OUTPUT_MATERIAL")]:      # an earlier run's
        nodes.remove(node)
    place = nodes.new("ShaderNodeTexCoord").outputs["Object"]

    def noise(scale, detail, turn=None):
        """Soft clouds; with *turn* (degrees) streaks that run that way."""
        node = nodes.new("ShaderNodeTexNoise")
        node.inputs["Scale"].default_value, node.inputs["Detail"].default_value = scale, detail
        link(place, node.inputs["Vector"])
        if turn is not None:
            drawn = nodes.new("ShaderNodeMapping")
            drawn.inputs["Rotation"].default_value, drawn.inputs["Scale"].default_value = (0.0, 0.0, math.radians(turn)), (0.10, 1.0, 1.0)
            link(place, drawn.inputs["Vector"])
            link(drawn.outputs[0], node.inputs["Vector"])
        return node.outputs[0]
    tone = nodes.new("ShaderNodeMapRange")
    tone.inputs["From Min"].default_value, tone.inputs["From Max"].default_value = 0.3, 0.7
    tone.inputs["To Min"].default_value, tone.inputs["To Max"].default_value = (1.0 - STUDIO_CLOUD) * STUDIO_PAPER, (1.0 + STUDIO_CLOUD) * STUDIO_PAPER
    link(noise(2.3, 5.0), tone.inputs["Value"])
    height, floor = nodes.new("ShaderNodeSeparateXYZ"), nodes.new("ShaderNodeMapRange")
    link(place, height.inputs[0])
    floor.inputs["From Min"].default_value, floor.inputs["From Max"].default_value = 0.0, 0.05         # none on the wall
    floor.inputs["To Min"].default_value, floor.inputs["To Max"].default_value = 1.0 - 2.0 * STUDIO_SCUFF, 1.0
    link(height.outputs["Z"], floor.inputs["Value"])
    shade = tone.outputs[0]
    for scale, turn in ((38.0, 20.0), (55.0, -65.0), (30.0, 100.0)):                              # where shoes have dragged
        mark, less = nodes.new("ShaderNodeMapRange"), nodes.new("ShaderNodeMath")
        mark.inputs["From Min"].default_value, mark.inputs["From Max"].default_value = 0.68, 0.80
        mark.inputs["To Min"].default_value = 1.0
        link(floor.outputs[0], mark.inputs["To Max"])
        link(noise(scale, 1.0, turn), mark.inputs["Value"])
        less.operation = "MULTIPLY"
        link(shade, less.inputs[0])
        link(mark.outputs[0], less.inputs[1])
        shade = less.outputs[0]
    grey = nodes.new("ShaderNodeCombineColor")
    for name, tint in (("Red", 1.0), ("Green", 0.995), ("Blue", 0.98)):
        part = nodes.new("ShaderNodeMath")
        part.operation, part.inputs[1].default_value = "MULTIPLY", tint
        link(shade, part.inputs[0])
        link(part.outputs[0], grey.inputs[name])
    link(grey.outputs[0], shader.inputs["Base Color"])
    normal = None
    for scale, detail, deep in ((0.9, 1.0, 0.012), (420.0, 2.0, 0.00025)):                        # waves, tooth; metres
        relief_bump = nodes.new("ShaderNodeBump")
        relief_bump.inputs["Distance"].default_value = deep
        link(noise(scale, detail), relief_bump.inputs["Height"])
        if normal is not None:
            link(normal, relief_bump.inputs["Normal"])
        normal = relief_bump.outputs[0]
    link(normal, shader.inputs["Normal"])
    shader.inputs["Roughness"].default_value, shader.inputs["Specular IOR Level"].default_value = 0.75, 0.25
    return paper


def _studio_camera_look(scene):
    """What a real lens and sensor add to a finished still: a trace of softness, darker corners, fine grain."""
    tree = bpy.data.node_groups.get("Studio Look")
    if tree is not None:
        bpy.data.node_groups.remove(tree)
    tree = bpy.data.node_groups.new("Studio Look", "CompositorNodeTree")
    tree.interface.new_socket(name="Image", socket_type="NodeSocketColor", in_out="OUTPUT")
    new, link = tree.nodes.new, tree.links.new

    def put(socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            link(value, socket)
        else:
            socket.default_value = value

    def calc(operation, a, b):
        node = new("ShaderNodeMath")
        node.operation = operation
        put(node.inputs[0], a)
        put(node.inputs[1], b)
        return node.outputs[0]

    def mix(blend, factor, a, b):
        node = new("ShaderNodeMix")
        node.data_type, node.blend_type = "RGBA", blend
        for name, value in (("Factor", factor), ("A", a), ("B", b)):
            put(next(s for s in node.inputs if s.name == name and s.enabled), value)
        return next(s for s in node.outputs if s.enabled)
    picture = new("CompositorNodeRLayers").outputs["Image"]
    blur = new("CompositorNodeBlur")
    blur.inputs["Size"].default_value = (1.5, 1.5)
    link(picture, blur.inputs["Image"])
    place = new("CompositorNodeImageCoordinates")
    link(picture, place.inputs[0])
    far = new("ShaderNodeVectorMath")                           # from the middle of the picture
    far.operation = "LENGTH"
    link(place.outputs["Normalized"], far.inputs[0])
    corner = calc("MULTIPLY", calc("POWER", far.outputs["Value"], 2.0), 0.22)
    grain = new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value, grain.inputs["Detail"].default_value = 0.55, 1.0
    link(place.outputs["Pixel"], grain.inputs["Vector"])
    level = calc("ADD", calc("SUBTRACT", 1.0, corner), calc("MULTIPLY", calc("SUBTRACT", grain.outputs[0], 0.5), 4.0 * STUDIO_GRAIN))
    grey = new("CompositorNodeCombineColor")
    for name in ("Red", "Green", "Blue"):
        link(level, grey.inputs[name])
    link(mix("MULTIPLY", 1.0, mix("MIX", STUDIO_SOFT, picture, blur.outputs[0]), grey.outputs[0]), new("NodeGroupOutput").inputs[0])
    scene.compositing_node_group, scene.render.compositor_device = tree, "CPU"                     # the GPU needs a display for it


def studio(height=1.80, detail=None, detail_from=-20.0, turn=-24.0, half=(0.74, 0.295), final=False, dark=False):
    """A photographer's studio round a figure of *height* that stands at the origin and looks to -y.

    Seamless grey paper, a little uneven and walked on, rises close behind the figure; to the sides and behind the camera
    there is room. Lights, paper and cameras hang on the empty ``Studio``: turn it about z to see another side (0 the
    front, 90 the figure's left, 180 the back), and the light comes along. The key is a softbox that stands high beside
    the figure, on the side its chest is turned to in the first view, so the light rakes over the cloth and every fold has
    a bright and a dark side; the wide fill is much weaker, the paper gives light back from below, and two
    tall strips from behind draw the outline, also of dark cloth.
    The cameras, all 85 mm: ``Studio Hero`` the whole figure in three-quarter view, the one the scene starts with;
    ``Studio Camera`` whole figure, straight on to the rig; ``Studio Upper`` and ``Studio Lower`` half figure round the
    shares *half* of the height; ``Studio Close-up`` 0.4 m of cloth round the point *detail*, from *detail_from* degrees.
    *dark*: a stronger fill, so that the folds on the shaded side of dark cloth can be read. Only for a garment that is navy,
    black or charcoal as a whole, and then in every picture and film of it: it washes out the folds of paler cloth.
    *final*: the settings of a finished picture, with the softness and grain of a real camera; without it, of a quick one."""
    for name in STUDIO:                                         # an earlier run's
        old = bpy.data.objects.get(name)
        if old is not None:
            data = old.data
            bpy.data.objects.remove(old, do_unlink=True)
            if data is not None and data.users == 0:
                bpy.data.batch_remove([data])
    scene = bpy.context.scene
    add = scene.collection.objects.link
    scene.render.resolution_x, scene.render.resolution_y = 1080, 1350
    scene.render.resolution_percentage = 160 if final else 80
    scene.cycles.samples, scene.cycles.use_denoising = 256 if final else 48, True
    scene.eevee.taa_render_samples = 128 if final else 32
    view = scene.view_settings
    view.view_transform = "AgX"
    view.look = "AgX - Base Contrast"
    view.exposure = 0.0
    world = scene.world or bpy.data.worlds.new("Studio World")
    scene.world, world.use_nodes = world, True
    shader = world.node_tree.nodes.get("Background")
    if shader is not None:
        shader.inputs["Color"].default_value, shader.inputs["Strength"].default_value = (0.90, 0.95, 1.0, 1.0), 0.06

    # The backdrop: seamless paper. A flat floor, then one round sweep into the wall: near behind the figure, far to the
    # sides and behind the camera, where a table or a camera on a crane finds room.
    sweep, wall, sides, steps = 2.4, 8.0, 128, 24
    verts, faces = [], []
    for i in range(steps + 3):
        t = min(max(i - 1, 0), steps) * math.pi / (2 * steps)
        for k in range(sides):
            a = 2 * math.pi * k / sides
            flat = 5.6 - 4.0 * math.sin(a)                      # +y lies behind the figure
            r = 0.4 if i == 0 else flat + sweep * math.sin(t)
            verts.append((r * math.cos(a), r * math.sin(a), (wall if i == steps + 2 else sweep - sweep * math.cos(t)) - 0.001))
    for i in range(steps + 2):
        faces += [(i * sides + k, i * sides + (k + 1) % sides, (i + 1) * sides + (k + 1) % sides, (i + 1) * sides + k) for k in range(sides)]
    mesh = bpy.data.meshes.new("Studio Floor")
    mesh.from_pydata(verts, [], [tuple(range(sides))] + [tuple(reversed(f)) for f in faces])
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.materials.append(_studio_paper())

    rig = bpy.data.objects.new("Studio", None)
    rig.empty_display_size, rig.rotation_euler = 0.3, (0.0, 0.0, math.radians(turn))
    add(rig)
    floor = bpy.data.objects.new("Studio Floor", mesh)
    floor.parent = rig
    add(floor)

    def stand(name, data, azimuth, elevation, distance, target):
        """An object on the rig, *distance* from *target*, that looks at it; *azimuth* from the camera's side to the right."""
        from mathutils import Vector
        a, e = math.radians(azimuth), math.radians(elevation)
        obj = bpy.data.objects.new(name, data)
        way = Vector((math.cos(e) * math.sin(a), -math.cos(e) * math.cos(a), math.sin(e)))
        obj.location = Vector(target) + distance * way
        obj.rotation_euler = way.to_track_quat("Z", "Y").to_euler()
        obj.parent = rig
        add(obj)
        return obj

    # Softboxes, as in a photographer's studio. The key stands beside the figure, not beside the camera: its light rakes over
    # the cloth, and every fold has a bright and a dark side. The fill is wide and near three stops weaker, for dark cloth
    # about one; the paper on the floor gives light back from below. Two tall strips behind the figure draw the outline.
    chest = (0.0, 0.0, 0.62 * height)
    for name, azimuth, elevation, distance, energy, wide, high, spread, color in (
            ("Studio Key", STUDIO_AZ, STUDIO_EL, 2.7, STUDIO_KEY, STUDIO_BOX, 1.4 * STUDIO_BOX, 180.0, (1.0, 0.965, 0.925)),
            ("Studio Fill", -0.62 * STUDIO_AZ, 12.0, 4.2, STUDIO_FILL_DARK if dark else STUDIO_FILL, 3.0, 3.0, 180.0, (0.95, 0.975, 1.0)),
            ("Studio Rim", 142.0, 18.0, 2.6, STUDIO_RIM, 0.3, 1.6, 70.0, (0.97, 0.985, 1.0)),
            ("Studio Edge", -146.0, 18.0, 2.6, 0.5 * STUDIO_RIM, 0.3, 1.6, 70.0, (0.97, 0.985, 1.0)),
            ("Studio Backdrop", 0.0, 0.0, 1.0, STUDIO_WALL, 1.6, 0.4, 140.0, (1.0, 0.985, 0.96))):
        data = bpy.data.lights.new(name, "AREA")
        data.shape, data.size, data.size_y = "RECTANGLE", wide, high
        data.energy, data.color, data.spread = energy, color, math.radians(spread)
        data.specular_factor = 0.45 if spread < 100.0 else 1.0  # on varnish the strips would draw a white line
        lamp = stand(name, data, azimuth, elevation, distance, chest)
        lamp.visible_camera = False
    # The last one hangs over the figure's back and makes a pool of light on the paper behind it, dark towards the edges.
    lamp.location, lamp.rotation_euler = (0.0, 1.0, 3.2), (math.radians(50.0), 0.0, 0.0)

    def camera(name, target, frame, azimuth=0.0, elevation=4.0):
        """An 85 mm camera that sees *frame* metres from top to bottom at *target*."""
        data = bpy.data.cameras.new(name)
        data.lens, data.sensor_width, data.clip_start = 85.0, 36.0, 0.05
        data.dof.use_dof, data.dof.focus_distance, data.dof.aperture_fstop = True, frame * 85.0 / 36.0 - 0.10, 8.0      # the chest, not the spine
        return stand(name, data, azimuth, elevation, frame * 85.0 / 36.0, target)

    hero = camera("Studio Hero", (0.0, 0.0, 0.487 * height), 1.12 * height, -14.0, 2.0)
    camera("Studio Camera", (0.0, 0.0, 0.487 * height), 1.12 * height)
    camera("Studio Upper", (0.0, 0.0, half[0] * height), 0.62 * height)
    camera("Studio Lower", (0.0, 0.0, half[1] * height), 0.68 * height)
    if detail is not None:
        a = math.radians(-turn)                                 # the rig is turned: so is the point on it
        x, y, z = detail
        near = camera("Studio Close-up", (x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a), z), 0.40, detail_from - turn, 6.0)
        near.data.dof.use_dof, near.data.dof.focus_distance, near.data.dof.aperture_fstop = True, 0.40 * 85.0 / 36.0, 11.0
    if final:
        _studio_camera_look(scene)
    scene.camera = hero
    manager = bpy.context.window_manager
    for window in (manager.windows if manager is not None else ()):
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.type = "MATERIAL"
                space.shading.use_scene_lights = space.shading.use_scene_world = True
                space.region_3d.view_perspective = "CAMERA"
                show = space.overlay                            # the wires of lights and cameras would cover the garment
                show.show_extras = show.show_relationship_lines = show.show_floor = show.show_axis_x = show.show_axis_y = show.show_cursor = False
    return rig


# --- studio:end ---

# --- fabrics:begin (generated from fabrics.py by splice.py; edit it there) ---
import json

import bpy

# One collection: no two garments share a near-equal colour. Linear RGB, as Blender takes it.
PALETTE = {
    "navy": (0.0099, 0.0126, 0.0235), "charcoal": (0.030, 0.031, 0.034), "grey": (0.112, 0.114, 0.118), "silver": (0.235, 0.236, 0.240),
    "white": (0.60, 0.60, 0.585), "ecru": (0.54, 0.495, 0.415), "stone": (0.40, 0.325, 0.225), "burgundy": (0.078, 0.0148, 0.0249), "petrol": (0.0085, 0.0225, 0.0320),
    "indigo": (0.0085, 0.0170, 0.042), "washed": (0.058, 0.098, 0.155),
    "clay": (0.33, 0.295, 0.26), "chalk": (0.34, 0.34, 0.33), "shoe": (0.022, 0.012, 0.008),
    "beech": (0.385, 0.255, 0.150), "maple": (0.44, 0.335, 0.225),
    "horn": (0.017, 0.0095, 0.0060), "pearl": (0.72, 0.68, 0.60), "leather": (0.235, 0.105, 0.042),
    "bottle": (0.0065, 0.036, 0.0200),
    "cognac": (0.215, 0.073, 0.024), "bordeaux": (0.060, 0.0065, 0.0115), "deep green": (0.0085, 0.030, 0.0185),
    "copper": (0.62, 0.30, 0.17), "brass": (0.58, 0.42, 0.20), "steel": (0.50, 0.50, 0.51),
}

# The tartan, half of one repeat, from its middle outwards: (where a stripe begins, its colour).
_RED, _GREEN, _CREAM, _NAVY = (0.26, 0.012, 0.016), (0.010, 0.046, 0.030), (0.42, 0.37, 0.26), (0.008, 0.012, 0.036)
TARTAN = ((0.0, _RED), (0.035, _GREEN), (0.24, _CREAM), (0.265, _GREEN), (0.33, _NAVY), (0.56, _GREEN), (0.60, _NAVY), (0.66, _GREEN), (0.70, _NAVY))

# threads: millimetres from one warp thread to the next, and from one weft thread to the next.
# weave: after how many threads it repeats, how many of them the warp lies over, how far it moves with each weft thread
# (0: at random, as in crepe). weft: how much paler the weft is than the warp, or what undyed yarn adds. melange: how unlike the yarns are.
# mottle: soft clouds a few millimetres wide, as in milled wool. relief: depth in millimetres. sheen: the bloom of loose fibre; above 0.1 dark wool shines like satin.
# pucker: how high, in millimetres, the cloth ripples beside a seam and at a hem.
# fuzz: loose fibre standing off the cloth, 0 to 1 (fuzz.py).
# gloss: how rough a smooth cloth is. shine: how strongly it mirrors; none on a matte cloth, or a dark one turns grey at a flat angle. streak: how far the highlight is drawn out across
# the long smooth threads on top, 0 to 1, as on a lining.
# slubs: thick places of a yarn, a few centimetres long, how many and how thick. even: a combed yarn, without wide streaks, 0 to 1. rub: how much paler a fold is where it is worn.
# through: how much of the light passes through a single layer, 0 to 1, and clear: how much paler it leaves than the cloth is; less at seams and hems, which have more layers.
# gaps: how dark it is between the threads, less where the fibre is raised.
WEAVES = {
    "worsted": dict(slubs=0.03, even=0.70, colour="navy", fuzz=0.12, threads=(0.36, 0.40), weave=(4, 2, -1), weft=1.5, melange=0.60, mottle=0.18, relief=0.12, sheen=0.04, pucker=0.25),
    "flannel": dict(slubs=0.15, colour="grey", fuzz=0.6, threads=(0.55, 0.60), weave=(4, 2, -1), weft=1.12, melange=0.42, mottle=0.30, relief=0.035, sheen=0.08, pucker=0.25, gaps=0.15),
    "poplin": dict(slubs=0.45, through=0.12, colour="ecru", fuzz=0.1, threads=(0.20, 0.36), weave=(2, 1, 1), weft=1.0, melange=0.10, mottle=0.03, relief=0.06, sheen=0.04, pucker=0.35),
    "denim": dict(slubs=1.0, rub=0.55, colour="indigo", fuzz=0.2, threads=(0.42, 0.58), weave=(4, 3, -1), weft=(0.150, 0.185, 0.235), melange=0.60, mottle=0.16, relief=0.20, sheen=0.04, fade=0.5, pucker=0.60),
    "crepe": dict(slubs=0.1, through=0.08, colour="burgundy", fuzz=0.03, threads=(0.45, 0.48), weave=(2, 1, 0), weft=1.15, melange=0.26, mottle=0.18, relief=0.16, sheen=0.0, pucker=0.30),
    "tartan": dict(slubs=0.15, colour="navy", fuzz=0.5, threads=(0.50, 0.50), weave=(4, 2, -1), weft=1.0, melange=0.25, mottle=0.05, relief=0.10, sheen=0.08, pucker=0.20),
    "twill": dict(slubs=0.35, rub=0.10, colour="stone", fuzz=0.05, threads=(0.38, 0.50), weave=(3, 2, -1), weft=1.08, melange=0.18, mottle=0.07, relief=0.13, sheen=0.04, pucker=0.45),
    "satin": dict(slubs=0.1, colour="charcoal", fuzz=0.0, threads=(0.13, 0.20), weave=(5, 4, 2), weft=1.0, melange=0.10, mottle=0.04, relief=0.01, sheen=0.0, gloss=0.60, pucker=0.30),
    "pongee": dict(slubs=0.0, colour="bottle", fuzz=0.0, threads=(0.13, 0.16), weave=(2, 1, 1), weft=1.04, melange=0.06, mottle=0.03, relief=0.015, sheen=0.0, gloss=0.62, shine=0.10, shaded=0.9, gaps=0.2, pucker=0.08, through=0.80, clear=1.8),
    "lining": dict(slubs=0.15, colour="charcoal", fuzz=0.0, threads=(0.09, 0.11), weave=(3, 2, -1), weft=1.12, melange=0.22, mottle=0.06, relief=0.02, sheen=0.0, gloss=0.62, shine=0.17, streak=0.70, gaps=0.2, pucker=0.35),
}


class _Shader:
    """The nodes of a new material, written as nested calls."""

    def __init__(self, name, colour):
        self.material = bpy.data.materials.new(name)
        self.material.diffuse_color = (*colour, 1.0)
        self.material.use_nodes = True
        self.nodes = self.material.node_tree.nodes
        self.end = next(n for n in self.nodes if n.type == "BSDF_PRINCIPLED")

    def put(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.material.node_tree.links.new(value, socket)
        else:
            socket.default_value = (*value, 1.0) if socket.type == "RGBA" and len(value) == 3 else value

    def add(self, kind, inputs=(), **settings):
        node = self.nodes.new("ShaderNode" + kind)
        for key, value in settings.items():
            setattr(node, key, value)
        for key, value in dict(inputs).items():
            self.put(node.inputs[key], value)
        return node

    def math(self, operation, *values):
        return self.add("Math", enumerate(values), operation=operation).outputs[0]

    def mix(self, factor, a, b, blend="MIX"):
        """*a* where *factor* is 0, *b* where it is 1."""
        node = self.add("Mix", data_type="RGBA", blend_type=blend)
        for name, value in (("Factor", factor), ("A", a), ("B", b)):
            self.put(next(s for s in node.inputs if s.name == name and s.enabled), value)
        return next(s for s in node.outputs if s.enabled)

    def ramp(self, value, low, high, to_low=0.0, to_high=1.0):
        inputs = {"Value": value, "From Min": low, "From Max": high, "To Min": to_low, "To Max": to_high}
        return self.add("MapRange", inputs, interpolation_type="SMOOTHSTEP").outputs[0]

    def vector(self, x, y):
        return self.add("CombineXYZ", {"X": x, "Y": y}).outputs[0]

    def noise(self, vector, scale, detail=2.0):
        return self.add("TexNoise", {"Vector": vector, "Scale": scale, "Detail": detail}).outputs[0]

    def surface(self, **inputs):
        for name, value in inputs.items():
            self.put(self.end.inputs[name.replace("_", " ")], value)


def _stripes(s, along, middle, sett):
    """The colours of the tartan across a cloth, mirrored about *middle* and repeated every *sett* metres."""
    ramp = s.add("ValToRGB", {0: s.math("DIVIDE", s.math("PINGPONG", s.math("SUBTRACT", along, middle), 0.5 * sett), 0.5 * sett)})
    ramp.color_ramp.interpolation = "CONSTANT"
    points = ramp.color_ramp.elements
    while len(points) < len(TARTAN):
        points.new(1.0)
    for point, (at, colour) in zip(points, TARTAN):
        point.position = at
        point.color = (*colour, 1.0)
    return ramp.outputs[0]


def fabric(name, kind, colour=None, sett=0.16, middle=0.0, stripe=None, turned=False, across=False, uv="", fuzz=None, worn=0.35):
    """"bag leather" (cognac, bordeaux, deep green), the knits "jersey" and "rib" (a neck band), or a woven cloth of WEAVES, in a colour of PALETTE, or any linear RGB. The threads run along the pattern: its UV map
    is in metres, the warp along v. *uv*: the name of that map, "" for the one that renders.

    Each thread is there at its true size, and fades into the mean of the cloth with the distance, before it is finer
    than a pixel: a close-up shows the weave, a whole figure no false pattern. Denim is worn pale where the attributes
    ``ppf_seam_near`` and ``ppf_edge_near`` of the finished view are above 0.
    *sett*, *middle*: the repeat of the tartan in metres, and the u in the middle of one. *stripe*: (metres from one
    stripe to the next, colour, u of one, its width). *turned*: pieces below v = 0 are cut turned over, u runs the other
    way. *across*: a piece cut across the cloth, its warp along u. *fuzz*: how much loose
    fibre stands off it, 0 to 1, None for the usual one of the cloth; ``grow_fuzz()`` makes the fibres. *worn*: how far it is
    from new and perfect, 0 to 1: yarns of uneven thickness and tone, slubs, folds and edges rubbed pale where the dye
    does that. Each object has its own, always the same."""
    if kind == "bag leather":
        return _bag_leather(name, PALETTE[colour or "cognac"] if isinstance(colour or "", str) else tuple(colour), uv, worn)
    if kind in ("jersey", "rib"):
        return _knit(name, kind, PALETTE[colour or "chalk"] if isinstance(colour or "", str) else tuple(colour), uv, worn, turned, across, fuzz)
    f = WEAVES[kind]
    colour = PALETTE[colour or f["colour"]] if isinstance(colour or "", str) else tuple(colour)
    s = _Shader(name, colour)
    split = s.add("SeparateXYZ", {0: s.add("UVMap", uv_map=uv).outputs[0]})
    u, v = split.outputs["X"], split.outputs["Y"]
    own = s.math("MULTIPLY", s.add("ObjectInfo").outputs["Random"], 7.0) if worn else 0.0      # metres: elsewhere on the bolt
    if turned:
        u = s.math("MULTIPLY", u, s.math("SIGN", v))
    across_ = across
    if across:
        u, v = v, u
    cloth = s.vector(u, v)
    wide, high = (0.001 * t for t in f["threads"])
    count, over, step = f["weave"]

    # The threads: which one is on top, and how round it is there.
    warp, weft = s.math("DIVIDE", u, wide), s.math("DIVIDE", v, high)
    if worn:                                                    # no yarn lies quite straight or is quite as thick as the next
        ends_, picks_ = (s.vector(s.math("ADD", a, own), s.math("MULTIPLY", b, 0.06)) for a, b in ((u, v), (v, u)))
        warp, weft = (s.math("ADD", t, s.math("MULTIPLY", s.math("SUBTRACT", s.noise(at, 420.0, 1.0), 0.5), 1.1 * worn)) for t, at in ((warp, ends_), (weft, picks_)))
    column, row = s.math("FLOOR", warp), s.math("FLOOR", weft)
    if step:
        place = s.math("FLOORED_MODULO", s.math("ADD", column, s.math("MULTIPLY", row, float(step))), float(count))
        top = s.math("LESS_THAN", place, over - 0.5)
    else:
        top = s.math("LESS_THAN", s.add("TexWhiteNoise", {"Vector": s.vector(column, row)}, noise_dimensions="2D").outputs[0], over / count)
    across = s.math("ADD", s.math("MULTIPLY", s.math("PINGPONG", warp, 0.5), top),
                    s.math("MULTIPLY", s.math("PINGPONG", weft, 0.5), s.math("SUBTRACT", 1.0, top)))
    round_ = s.math("SQRT", s.math("MULTIPLY", across, 2.0))
    # How much of the weave, and of one thread, can be seen from here: a repeat of it needs some pixels.
    away = s.add("CameraData").outputs["View Distance"]
    repeat = 0.001 * count * min(f["threads"])
    weave = s.ramp(away, 800.0 * repeat, 2200.0 * repeat, 1.0, 0.0)
    thread = s.ramp(away, 900.0 * wide, 2600.0 * wide, 1.0, 0.0)
    seen = s.math("ADD", over / count, s.math("MULTIPLY", s.math("SUBTRACT", top, over / count), weave))

    # Colour: warp and weft, each yarn a little unlike the next, the gaps between them dark.
    if kind == "tartan":
        ends, picks = _stripes(s, u, middle, sett), _stripes(s, v, 0.62 * sett, sett)
    else:
        ends, picks = colour, tuple(0.4 * c + w for c, w in zip(colour, f["weft"])) if isinstance(f["weft"], tuple) else tuple(c * f["weft"] for c in colour)
    if stripe is not None:
        gap, line, start, broad = (*stripe, 0.001)[:4]
        beside = s.math("PINGPONG", s.math("SUBTRACT", u, start), 0.5 * gap)
        apart = s.ramp(away, 1100.0 * gap, 2400.0 * gap, 1.0, 0.0)   # like the threads: into the mean before it could flicker
        on = s.math("ADD", broad / gap, s.math("MULTIPLY", s.math("SUBTRACT", s.math("LESS_THAN", beside, 0.5 * broad), broad / gap), apart))
        ends = s.mix(s.math("MULTIPLY", on, 0.8), ends, line)
    near = s.math("MAXIMUM", *(s.add("Attribute", attribute_name=n).outputs["Fac"] for n in ("ppf_seam_near", "ppf_edge_near")))
    ripple = s.noise(cloth, 110.0, 1.0)
    if "fade" in f or (worn and "rub" in f):
        # What rubs takes the dye from the crown of the raised warp threads and from nothing else: the twill stays to be
        # seen and its lines turn light, on a narrow crest. Never quite: a warp as pale as the weft would show no lines. From afar it is the mean over the weave.
        crown = s.math("ADD", 0.45, s.math("MULTIPLY", s.math("SUBTRACT", s.ramp(round_, 0.55, 0.92), 0.45), thread))
        # A seam or a hem draws the cloth into short oblique ropes a few millimetres wide: only their tops rub, less and less away from it. The fold of a hem rubs all along.
        ropes = s.ramp(s.noise(s.vector(s.math("ADD", s.math("ADD", u, own), s.math("MULTIPLY", v, 0.7)), s.math("MULTIPLY", s.math("SUBTRACT", v, s.math("MULTIPLY", u, 0.7)), 0.30)), 210.0, 2.0), 0.40, 0.68)
        # Beside a seam, not in it: the groove itself is out of reach.
        by_seam, by_edge = (s.add("Attribute", attribute_name=n).outputs["Fac"] for n in ("ppf_seam_near", "ppf_edge_near"))
        beside = s.math("MAXIMUM", s.math("MULTIPLY", s.ramp(by_seam, 0.45, 0.85), s.ramp(by_seam, 0.86, 0.97, 0.38, 0.0)), s.ramp(by_edge, 0.25, 0.95))
        fold = s.math("MULTIPLY", s.ramp(by_edge, 0.86, 0.98), s.ramp(s.noise(s.vector(s.math("ADD", u, own), v), 90.0, 2.0), 0.30, 0.62, 0.25, 0.95))
        seam = s.math("MULTIPLY", s.math("MAXIMUM", s.math("MULTIPLY", beside, ropes), fold), f.get("fade", 0.0) + 0.6 * worn * f.get("rub", 0.0))
        crest = s.math("MULTIPLY", s.ramp(s.add("NewGeometry").outputs["Pointiness"], 0.507, 0.538), s.ramp(s.noise(s.vector(s.math("ADD", u, own), v), 55.0, 3.0), 0.30, 0.62, 0.15, 1.0))
        each = s.ramp(s.add("TexWhiteNoise", {"Vector": s.vector(column, 0.0)}, noise_dimensions="2D").outputs[0], 0.0, 1.0, 0.25, 0.80)      # no two threads alike
        each = s.math("ADD", 0.52, s.math("MULTIPLY", s.math("SUBTRACT", each, 0.52), thread))
        rubbed = s.math("MAXIMUM", seam, s.math("MULTIPLY", crest, min(1.0, 2.2 * worn) * f.get("rub", 0.0)))
        ends = s.mix(s.math("MULTIPLY", s.math("MINIMUM", rubbed, 0.75), s.math("MULTIPLY", crown, each)), ends, (0.34, 0.43, 0.55) if "fade" in f else tuple(min(0.8, 1.35 * c) for c in colour))
    base = s.mix(seen, picks, ends)
    even = f.get("even", 0.0)
    def yarns(scale, along=0.05):
        """Fibre and slubs: streaks that run along the warp where it is on top, along the weft elsewhere."""
        return s.mix(seen, s.noise(s.vector(s.math("MULTIPLY", u, along), v), scale), s.noise(s.vector(u, s.math("MULTIPLY", v, along)), scale))
    if even:                                                    # combed: the melange is short fine flecks
        yarn = s.math("ADD", yarns(1100.0 * (1.0 + even), 0.05 + 0.10 * even), s.math("MULTIPLY", s.math("SUBTRACT", yarns(330.0), 0.5), 1.0 - even))
        yarn = s.math("ADD", yarn, 0.5)
    else:
        yarn = s.math("ADD", yarns(1100.0), yarns(330.0))
    uneven = s.math("MULTIPLY", s.math("SUBTRACT", yarn, 1.0), 1.4 * f["melange"])
    if worn:
        # Bands of yarn a little darker or paler, 1 to 10 mm wide and very long, and the thick places of single yarns.
        def bands(at):
            long_ = s.add("VectorMath", {0: at, 1: (1.0, 0.25, 1.0)}, operation="MULTIPLY").outputs[0]
            return s.math("ADD", s.math("SUBTRACT", s.noise(long_, 900.0, 1.0), 0.5), s.math("MULTIPLY", s.math("SUBTRACT", s.noise(long_, 170.0, 3.0), 0.5), 0.45))
        uneven = s.math("ADD", uneven, s.math("MULTIPLY", s.mix(seen, bands(picks_), bands(ends_)), 0.55 * worn * (1.0 - even)))
        slub = s.mix(seen, *(s.ramp(s.noise(s.add("VectorMath", {0: at, 1: (1.0, 0.5, 1.0)}, operation="MULTIPLY").outputs[0], 1.0 / size, 0.0), 0.80 - 0.10 * f["slubs"], 0.88)
                             for at, size in ((picks_, 1.6 * high), (ends_, 1.6 * wide))))
        slub = s.math("MULTIPLY", slub, f["slubs"] * min(1.0, 1.4 * worn))
        uneven = s.math("ADD", uneven, s.math("MULTIPLY", slub, 0.55))
    clouds = s.math("MULTIPLY", s.math("SUBTRACT", s.noise(cloth, 260.0, 3.0), 0.5), 2.0 * f["mottle"])
    gaps = s.math("MULTIPLY", s.math("SUBTRACT", round_, 0.67), s.math("MULTIPLY", thread, f.get("gaps", 0.5)))
    light = s.math("ADD", 1.0, s.math("ADD", gaps, s.math("ADD", uneven, clouds)))
    base = s.mix(1.0, base, s.add("CombineColor", {"Red": light, "Green": light, "Blue": light}).outputs[0], "MULTIPLY")
    height = s.math("ADD", s.math("MULTIPLY", round_, thread), s.math("MULTIPLY", s.math("SUBTRACT", top, over / count), s.math("MULTIPLY", weave, 0.6)))
    if worn:
        height = s.math("ADD", height, s.math("MULTIPLY", slub, 1.2))
    bump = s.add("Bump", {"Height": height, "Strength": 0.6, "Distance": 0.001 * f["relief"]})
    large = s.math("MULTIPLY", s.math("MULTIPLY", near, near), s.math("MULTIPLY", ripple, f["pucker"]))
    s.put(bump.inputs["Normal"], s.add("Bump", {"Height": large, "Strength": 1.0, "Distance": 0.001}).outputs[0])
    # No bloom on what is seen edge on: it would draw a white line along every cut edge that the light grazes.
    bloom = s.ramp(s.add("LayerWeight").outputs["Facing"], 0.45, 0.80, f["sheen"], 0.0) if f["sheen"] else 0.0
    gloss = "gloss" in f
    shine = f.get("shine", 0.22 if gloss else 0.0)
    if "shaded" in f:                                           # at a flat angle the threads stand in each other's light: no mirror there
        flat = s.add("LayerWeight", {"Blend": 0.5}).outputs["Facing"]
        shine = s.math("MULTIPLY", shine, s.ramp(flat, 0.35, 0.90, 1.0, 1.0 - f["shaded"]))
    s.surface(Base_Color=base, Roughness=f.get("gloss", 1.0), Specular_IOR_Level=shine, Normal=bump.outputs[0],
              Diffuse_Roughness=0.0 if gloss else 1.0, Sheen_Weight=bloom, Sheen_Roughness=0.45,
              Sheen_Tint=tuple(0.7 + 0.3 * c / max(colour) for c in colour))
    if "streak" in f:                                           # the threads on top run along the warp
        # Fine lines along the warp that shine more and less, and a slack cloth's low ripples, which break up the light.
        lines = s.math("ADD", s.noise(s.vector(u, s.math("MULTIPLY", v, 0.02)), 1300.0), s.noise(s.vector(u, s.math("MULTIPLY", v, 0.05)), 560.0))
        slack = s.add("Bump", {"Height": s.noise(s.vector(s.math("MULTIPLY", u, 1.6), v), 38.0, 2.0), "Strength": 1.0, "Distance": 0.0004})
        s.put(slack.inputs["Normal"], bump.outputs[0])
        s.surface(Normal=slack.outputs[0], Roughness=s.ramp(lines, 0.75, 1.25, f["gloss"] - 0.04, f["gloss"] + 0.06), Specular_Tint=tuple(0.35 + 0.65 * c / max(colour) for c in colour),
                  Anisotropic=f["streak"], Anisotropic_Rotation=0.25 if across_ else 0.0, Tangent=s.add("Tangent", direction_type="UV_MAP", uv_map=uv).outputs[0])
    if "through" in f:                                          # it glows in its own colour where the light is behind it
        layers = s.math("SUBTRACT", 1.0, s.math("MULTIPLY", s.ramp(near, 0.55, 0.95), 0.75))
        glow = s.mix(1.0, base, s.add("CombineColor", {"Red": layers, "Green": layers, "Blue": layers}).outputs[0], "MULTIPLY")
        if "clear" in f:
            glow = s.mix(1.0, glow, (f["clear"],) * 3, "MULTIPLY")
        # The finished view is two surfaces: the root of the colour in each gives the colour once.
        glow = s.add("Gamma", {"Color": glow, "Gamma": 0.5}).outputs[0]
        both = s.nodes.new("ShaderNodeMixShader")
        link = s.material.node_tree.links.new
        both.inputs[0].default_value = f["through"]           # more layers swallow light, they do not reflect more
        end = next(n for n in s.nodes if n.type == "OUTPUT_MATERIAL")
        link(s.end.outputs[0], both.inputs[1])
        link(s.add("BsdfTranslucent", {"Color": glow, "Normal": bump.outputs[0]}).outputs[0], both.inputs[2])
        link(both.outputs[0], end.inputs["Surface"])
    s.material["fuzz"] = json.dumps(dict(kind=kind, amount=f["fuzz"] if fuzz is None else fuzz, colour=tuple(colour), sett=sett, middle=middle,
                                         turned=turned, across=across_, uv=uv))
    return s.material


def _knit(name, kind, colour, uv, worn, turned, across, fuzz):
    """Single jersey of a T-shirt, 14 wales and 19 courses to the centimetre, the wales along v; or the 1 by 1 rib of its neck band,
    whose wales stand up in turn. Up close each stitch is a small V; from afar only the soft unevenness of the yarn is left."""
    s = _Shader(name, colour)
    split = s.add("SeparateXYZ", {0: s.add("UVMap", uv_map=uv).outputs[0]})
    u, v = split.outputs["X"], split.outputs["Y"]
    if turned:
        u = s.math("MULTIPLY", u, s.math("SIGN", v))
    if across:
        u, v = v, u
    own = s.math("MULTIPLY", s.add("ObjectInfo").outputs["Random"], 7.0)
    place = s.vector(s.math("ADD", u, own), v)
    wale, course = 0.00070, 0.00052
    away = s.add("CameraData").outputs["View Distance"]
    stitch, rib = (s.ramp(away, 700.0 * w, 2000.0 * w, 1.0, 0.0) for w in (wale, 2.0 * wale))
    x = s.math("ADD", s.math("DIVIDE", u, wale), s.math("MULTIPLY", s.math("SUBTRACT", s.noise(place, 420.0, 1.0), 0.5), 0.5 * worn))
    side = s.math("SUBTRACT", 0.5, s.math("PINGPONG", x, 0.5))              # 0 in the middle of a wale, 0.5 between two
    leg = s.math("DIVIDE", s.math("SUBTRACT", side, 0.25), 0.25)
    leg = s.math("SQRT", s.math("MAXIMUM", s.math("SUBTRACT", 1.0, s.math("MULTIPLY", leg, leg)), 0.0))
    along = s.math("FRACT", s.math("ADD", s.math("DIVIDE", v, course), s.math("MULTIPLY", side, 1.6)))
    loop = s.math("SINE", s.math("MULTIPLY", along, 3.14159))
    height = s.math("MULTIPLY", leg, s.math("ADD", 0.45, s.math("MULTIPLY", loop, 0.55)))
    # A wale that is a little fuller than the next, faint, and the mixture of the fibres. No streaks across: that is woven cloth.
    rows = s.noise(s.vector(s.math("ADD", u, own), s.math("MULTIPLY", v, 0.03)), 1100.0, 1.0)
    light = s.math("ADD", 1.0, s.math("MULTIPLY", s.math("SUBTRACT", rows, 0.5), 0.06 + 0.16 * worn))
    light = s.math("ADD", light, s.math("MULTIPLY", s.math("SUBTRACT", s.noise(place, 1500.0, 2.0), 0.5), 0.16))
    light = s.math("ADD", light, s.math("MULTIPLY", s.math("SUBTRACT", height, 0.50), s.math("MULTIPLY", stitch, 0.55)))
    # What is left of it from afar, a few millimetres wide: the yarn runs along the courses, thicker here and thinner there,
    # and the limp cloth never lies quite even. Without this its soft shading looks like satin.
    yarn = s.noise(s.vector(s.math("MULTIPLY", s.math("ADD", u, own), 0.16), v), 620.0, 2.0)
    light = s.math("ADD", light, s.math("MULTIPLY", s.math("SUBTRACT", yarn, 0.5), 0.55 * worn))
    light = s.math("ADD", light, s.math("MULTIPLY", s.math("SUBTRACT", s.noise(place, 260.0, 2.0), 0.5), 0.40 * worn))
    uneven = s.math("ADD", s.math("MULTIPLY", s.noise(place, 230.0, 2.0), 0.4), s.noise(place, 75.0, 1.0))
    normal = s.add("Bump", {"Height": uneven, "Strength": 1.0, "Distance": 0.00066 * worn}).outputs[0]
    if kind == "rib":
        up = s.ramp(s.math("PINGPONG", x, 1.0), 0.15, 0.85)
        light = s.math("MULTIPLY", light, s.math("ADD", 0.78, s.math("MULTIPLY", s.math("SUBTRACT", up, 0.5), s.math("MULTIPLY", rib, 0.34))))
        normal = s.add("Bump", {"Height": s.math("MULTIPLY", up, rib), "Strength": 0.7, "Distance": 0.00022, "Normal": normal}).outputs[0]
    near = s.math("MAXIMUM", *(s.add("Attribute", attribute_name=n).outputs["Fac"] for n in ("ppf_seam_near", "ppf_edge_near")))
    pucker = s.add("Bump", {"Height": s.math("MULTIPLY", s.math("MULTIPLY", near, near), s.noise(place, 110.0, 1.0)), "Strength": 1.0, "Distance": 0.0004})
    s.put(pucker.inputs["Normal"], normal)
    bump = s.add("Bump", {"Height": s.math("MULTIPLY", height, stitch), "Strength": 0.7, "Distance": 0.00020, "Normal": pucker.outputs[0]})
    base = s.mix(1.0, colour, s.add("CombineColor", {"Red": light, "Green": light, "Blue": light}).outputs[0], "MULTIPLY")
    s.surface(Base_Color=base, Roughness=1.0, Diffuse_Roughness=1.0, Specular_IOR_Level=0.0, Normal=bump.outputs[0], Sheen_Weight=0.0)
    s.material["fuzz"] = json.dumps(dict(kind=kind, amount=0.15 if fuzz is None else fuzz, colour=tuple(colour), sett=0.16, middle=0.0, turned=turned, across=across, uv=uv))
    return s.material


def _bag_leather(name, colour, uv, worn):
    """Full grain leather for a bag: soft pebbles of about two thirds of a millimetre, larger and flatter in places, with pores between
    them; waxed unevenly; darker in its folds, and at seams and turned edges, where wax and hands gather."""
    s = _Shader(name, colour)
    place = s.add("VectorMath", {0: s.add("UVMap", uv_map=uv).outputs[0] if uv else s.add("TexCoord").outputs["Object"], 1: s.vector(s.math("MULTIPLY", s.add("ObjectInfo").outputs["Random"], 7.0), 0.0)}, operation="ADD").outputs[0]
    bend = s.add("VectorMath", {0: s.add("TexNoise", {"Vector": place, "Scale": 300.0, "Detail": 2.0}).outputs["Color"], 1: (0.0011, 0.0011, 0.0)}, operation="MULTIPLY").outputs[0]
    at = s.add("VectorMath", {0: place, 1: bend}, operation="ADD").outputs[0]
    away = s.add("CameraData").outputs["View Distance"]
    close = s.ramp(away, 1.2, 4.0, 1.0, 0.0)                    # gone into the mean before it is finer than a pixel
    valley = s.add("TexVoronoi", {"Vector": at, "Scale": 1230.0}, feature="DISTANCE_TO_EDGE").outputs["Distance"]
    pebble = s.ramp(valley, 0.0, 0.32)
    flat = s.ramp(s.noise(place, 38.0, 2.0), 0.35, 0.65, 0.45, 1.0)      # belly and back of the hide
    pore = s.math("MULTIPLY", s.ramp(s.noise(place, 3400.0, 0.0), 0.70, 0.78), close)
    grain = s.math("SUBTRACT", s.math("MULTIPLY", pebble, flat), s.math("MULTIPLY", pore, 0.4))
    near = s.math("MAXIMUM", *(s.add("Attribute", attribute_name=n).outputs["Fac"] for n in ("ppf_seam_near", "ppf_edge_near")))
    fold = s.ramp(s.add("NewGeometry").outputs["Pointiness"], 0.44, 0.50, 1.0, 0.0)
    clouds = s.math("SUBTRACT", s.noise(place, 24.0, 4.0), 0.5)
    tone = s.math("ADD", 1.0, s.math("MULTIPLY", clouds, 0.35 + 0.35 * worn))
    tone = s.math("SUBTRACT", tone, s.math("MULTIPLY", s.math("SUBTRACT", 1.0, pebble), s.math("MULTIPLY", close, 0.22)))
    tone = s.math("SUBTRACT", tone, s.math("MULTIPLY", s.math("MAXIMUM", fold, s.ramp(near, 0.4, 1.0, 0.0, 0.8)), 0.22 + 0.30 * worn))
    base = s.mix(1.0, colour, s.add("CombineColor", {"Red": tone, "Green": tone, "Blue": tone}).outputs[0], "MULTIPLY")
    relief = s.add("Bump", {"Height": s.math("MULTIPLY", grain, s.math("ADD", 0.25, s.math("MULTIPLY", close, 0.75))), "Strength": 0.55, "Distance": 0.00016})
    rough = s.math("SUBTRACT", s.math("ADD", 0.47, s.math("MULTIPLY", clouds, 0.22)), s.math("MULTIPLY", pebble, 0.05))
    if worn:
        # Rubbed smooth and a little paler on what stands out; fine wrinkles where it has been bent.
        high = s.math("MULTIPLY", s.ramp(s.add("NewGeometry").outputs["Pointiness"], 0.505, 0.56), s.ramp(s.noise(place, 60.0, 3.0), 0.35, 0.65, 0.2, 1.0))
        base = s.mix(s.math("MULTIPLY", high, 0.45 * worn), base, tuple(min(0.8, 1.7 * c + 0.01) for c in colour))
        rough = s.math("SUBTRACT", rough, s.math("MULTIPLY", high, 0.12 * worn))
        line = s.ramp(s.add("TexVoronoi", {"Vector": s.add("VectorMath", {0: at, 1: s.vector(0.5, 1.0)}, operation="MULTIPLY").outputs[0], "Scale": 260.0}, feature="DISTANCE_TO_EDGE").outputs["Distance"], 0.0, 0.12, 0.0, 1.0)
        curved = s.math("ABSOLUTE", s.math("SUBTRACT", s.add("NewGeometry").outputs["Pointiness"], 0.5))
        where = s.math("MULTIPLY", s.ramp(s.noise(place, 30.0, 2.0), 0.40, 0.60, 0.0, 1.0), s.ramp(curved, 0.010, 0.030))
        s.put(relief.inputs["Normal"], s.add("Bump", {"Height": s.math("MULTIPLY", line, where), "Strength": 0.45 * worn, "Distance": 0.0002}).outputs[0])
    s.surface(Base_Color=base, Roughness=rough, Specular_IOR_Level=0.45, Normal=relief.outputs[0], Coat_Weight=0.10, Coat_Roughness=0.35)
    return s.material


def _wood(name, kind, colour):
    """Turned and waxed wood, for a figure that has been carved (``Body.carve``): rings about the heart of the tree, so they
    show as lines along a limb and as rings where the form cuts across them; long fibres, fine pores, and in beech the
    short flecks of the rays. Where two parts meet there is a fine groove."""
    s = _Shader(name, colour)
    beech = kind == "beech"
    joint = s.add("Attribute", attribute_name="wood_joint").outputs["Fac"]
    here, there = (s.add("Attribute", attribute_name=n).outputs["Vector"] for n in ("wood", "wood_far"))
    pick = s.add("Mix", data_type="VECTOR")
    for key, value in (("Factor", s.math("LESS_THAN", joint, 0.0)), ("A", here), ("B", there)):
        s.put(next(i for i in pick.inputs if i.name == key and i.enabled), value)
    place = next(o for o in pick.outputs if o.enabled)

    def along(x, z):
        """The place, drawn out along the fibres."""
        return s.add("VectorMath", {0: place, 1: (x, x, z)}, operation="MULTIPLY").outputs[0]
    split = s.add("SeparateXYZ", {0: place}).outputs
    piece = s.add("TexWhiteNoise", {"W": s.math("ROUND", s.math("DIVIDE", split[2], 3.0))}, noise_dimensions="1D").outputs[0]
    # The rings: about 3 mm a year, never round, some years wide and some narrow; pale early wood, a darker end of the year.
    radius = s.math("SQRT", s.math("ADD", s.math("MULTIPLY", split[0], split[0]), s.math("MULTIPLY", split[1], split[1])))
    sway = s.math("MULTIPLY", s.math("SUBTRACT", s.noise(along(1.0, 0.22), 14.0, 2.0), 0.5), 0.030)
    fine = s.math("MULTIPLY", s.math("SUBTRACT", s.noise(along(1.0, 0.10), 90.0, 2.0), 0.5), 0.0022)
    years = s.math("DIVIDE", s.math("ADD", radius, s.math("ADD", sway, fine)), 0.0034 if beech else 0.0042)
    years = s.math("ADD", years, s.math("MULTIPLY", s.noise(s.vector(s.math("MULTIPLY", years, 0.23), piece), 1.0, 1.0), 3.0))
    year = s.math("FRACT", years)
    rings = s.add("Attribute", attribute_name="wood_rings").outputs["Fac"]
    calm = s.math("SUBTRACT", 1.0, rings)                       # where they show less, they also run out softly
    late = s.math("MULTIPLY", s.ramp(year, 0.25, 0.93), s.ramp(year, s.math("SUBTRACT", 0.94, s.math("MULTIPLY", s.math("MINIMUM", calm, 0.3), 1.0)), 1.0, 1.0, 0.0))
    late = s.math("MULTIPLY", late, rings)
    late = s.math("MULTIPLY", late, s.ramp(s.noise(s.vector(s.math("FLOOR", years), piece), 0.7, 1.0), 0.3, 0.7, 0.35, 1.0))
    # Closer than a year: fibres, pores and rays, gone into the mean before they are finer than a pixel.
    away = s.add("CameraData").outputs["View Distance"]
    close = s.ramp(away, 1.2, 5.0, 1.0, 0.0)
    fibre = s.math("SUBTRACT", s.noise(along(1.0, 0.018), 1100.0, 3.0), 0.5)
    pore = s.math("MULTIPLY", s.ramp(s.noise(along(1.0, 0.05), 2600.0, 1.0), 0.66, 0.74), close)
    clouds = s.math("SUBTRACT", s.noise(along(1.0, 0.25), 22.0, 3.0), 0.5)
    tone = s.math("ADD", 1.0, s.math("ADD", s.math("MULTIPLY", clouds, 0.30), s.math("MULTIPLY", s.math("SUBTRACT", piece, 0.5), 0.10)))
    tone = s.math("ADD", tone, s.math("SUBTRACT", s.math("MULTIPLY", fibre, 0.45 if beech else 0.30), s.math("MULTIPLY", pore, 0.22 if beech else 0.10)))
    if beech:
        ray = s.math("MULTIPLY", s.ramp(s.noise(along(1.0, 0.22), 1000.0, 0.0), 0.68, 0.76), close)
        tone = s.math("SUBTRACT", tone, s.math("MULTIPLY", ray, 0.16))
    groove = s.ramp(s.math("ABSOLUTE", joint), 0.0003, 0.0013)
    tone = s.math("MULTIPLY", tone, s.ramp(groove, 0.0, 0.8, 0.22, 1.0))
    dark = tuple(c * f for c, f in zip(colour, (0.79, 0.70, 0.60) if beech else (0.82, 0.75, 0.67)))
    base = s.mix(1.0, s.mix(late, colour, dark), s.add("CombineColor", {"Red": tone, "Green": tone, "Blue": tone}).outputs[0], "MULTIPLY")
    relief = s.add("Bump", {"Height": s.math("SUBTRACT", s.math("MULTIPLY", fibre, close), pore), "Strength": 0.25, "Distance": 0.00006})
    s.put(relief.inputs["Normal"], s.add("Bump", {"Height": groove, "Strength": 0.6, "Distance": 0.0006}).outputs[0])
    rough = s.math("ADD", s.math("ADD", 0.46, s.math("MULTIPLY", s.math("MINIMUM", calm, 0.3), 0.4)), s.math("ADD", s.math("MULTIPLY", clouds, 0.16), s.math("MULTIPLY", late, -0.05)))
    rough = s.math("ADD", rough, s.math("MULTIPLY", s.math("SUBTRACT", 1.0, groove), 0.4))         # nothing shines in the groove
    s.surface(Base_Color=base, Roughness=rough, Specular_IOR_Level=0.35, Normal=relief.outputs[0],
              Coat_Weight=s.math("MULTIPLY", groove, 0.12), Coat_Roughness=0.32)
    return s.material


def trimming(name, kind, colour=None, uv="", worn=0.35):
    """What is sewn on: "horn", "pearl", "metal", "leather", "thread", "edge paint" (on the cut edge of a bag's leather); and what is worn below or beside
    the garment: "wood" (beech or maple), "figure", "jersey", "shoe". In a colour of PALETTE or any linear RGB.
    *uv*: the name of a UV map in metres that its grain follows, "" for the place in space. *worn*: how far it is from new, 0 to 1:
    fine scratches and finger marks on metal, horn and pearl, creases in leather."""
    usual = {"metal": "steel", "thread": "ecru", "figure": "clay", "jersey": "chalk", "edge paint": "cognac"}.get(kind, kind)
    if kind == "wood":
        return _wood(name, colour or "beech", PALETTE[colour or "beech"])
    colour = PALETTE[colour or usual] if isinstance(colour or "", str) else tuple(colour)
    if kind == "leather":
        return _bag_leather(name, colour, uv, worn)
    s = _Shader(name, colour)
    place = s.add("UVMap", uv_map=uv).outputs[0] if uv else s.add("TexCoord").outputs["Object"]
    part = s.add("SeparateXYZ", {0: place})
    streaks = s.noise(s.vector(part.outputs[0], s.math("MULTIPLY", s.math("ADD", part.outputs[1], part.outputs[2]), 0.2)), 420.0, 3.0)
    pale = tuple(min(1.0, 5.0 * c) for c in colour)
    if worn:
        place = s.add("VectorMath", {0: place, 1: s.vector(s.math("MULTIPLY", s.add("ObjectInfo").outputs["Random"], 3.0), 0.0)}, operation="ADD").outputs[0]
        # Finger marks: blurred patches of 1 to 2 cm. Scratches: hair lines, most in one direction, a few across.
        marks = s.ramp(s.noise(place, 85.0, 4.0), 0.42, 0.66, 0.0, 0.16 * worn)
        lines = 0.0
        for k, (turn, rare) in enumerate((((0.3, 0.9, 0.2), 0.73), ((0.3, 0.9, 1.5), 0.79))):
            way = s.add("Mapping", {"Vector": place, "Rotation": turn, "Scale": (1.0, 0.02, 0.02), "Location": (0.37 * k, 0.0, 0.0)}).outputs[0]
            line = s.math("MULTIPLY", s.ramp(s.noise(way, 4200.0, 0.0), rare, rare + 0.05), s.ramp(s.noise(place, 160.0 + 40.0 * k, 1.0), 0.45, 0.62))
            lines = s.math("MAXIMUM", lines, line)
        scratched = s.add("Bump", {"Height": lines, "Strength": min(1.0, 1.3 * worn), "Distance": 0.000006}, invert=True).outputs[0]
    if kind == "horn":
        s.surface(Base_Color=s.mix(s.ramp(streaks, 0.4, 0.8, 0.0, 0.45), colour, pale), Roughness=0.28, Specular_IOR_Level=0.5)
    elif kind == "pearl":
        s.surface(Base_Color=colour, Roughness=0.22, Coat_Weight=0.3, Coat_Roughness=0.1)
    elif kind == "metal":
        s.surface(Base_Color=colour, Metallic=1.0, Roughness=s.ramp(streaks, 0.3, 0.7, 0.28, 0.36))
        if worn:
            s.surface(Roughness=s.math("ADD", s.ramp(streaks, 0.3, 0.7, 0.27, 0.35), s.math("ADD", marks, s.math("MULTIPLY", lines, 0.15 * worn))), Normal=scratched)
    elif kind == "edge paint":                                  # thick lacquer, rubbed smooth by hand: never quite even
        wave = s.add("Bump", {"Height": s.noise(place, 380.0, 2.0), "Strength": 0.35, "Distance": 0.0002})
        s.surface(Base_Color=tuple(0.45 * c for c in colour), Roughness=s.ramp(s.noise(place, 120.0, 3.0), 0.3, 0.7, 0.26, 0.40), Specular_IOR_Level=0.5, Normal=wave.outputs[0])
    elif kind == "shoe":
        grain = s.add("TexVoronoi", {"Vector": place, "Scale": 1500.0}, feature="DISTANCE_TO_EDGE").outputs["Distance"]
        bump = s.add("Bump", {"Height": s.ramp(grain, 0.0, 0.25), "Strength": 0.15, "Distance": 0.00012})
        cloudy = s.ramp(s.noise(place, 130.0, 4.0), 0.3, 0.7)
        s.surface(Base_Color=s.mix(cloudy, tuple(0.85 * c for c in colour), colour), Roughness=s.math("ADD", 0.40, s.math("MULTIPLY", cloudy, 0.10)), Specular_IOR_Level=0.35, Normal=bump.outputs[0])
    elif kind in ("figure", "jersey"):
        fine = s.noise(place, 700.0 if kind == "figure" else 2600.0, 3.0)
        bump = s.add("Bump", {"Height": fine, "Strength": 0.12, "Distance": 0.0003 if kind == "figure" else 0.0001})
        s.surface(Base_Color=s.mix(fine, tuple(0.88 * c for c in colour), tuple(1.12 * c for c in colour)), Roughness=0.85 if kind == "figure" else 1.0, Diffuse_Roughness=1.0,
                  Specular_IOR_Level=0.15 if kind == "figure" else 0.03, Sheen_Weight=0.0 if kind == "figure" else 0.05, Normal=bump.outputs[0])
    else:
        s.surface(Base_Color=s.mix(streaks, tuple(0.7 * c for c in colour), tuple(1.3 * c for c in colour)), Roughness=0.7, Specular_IOR_Level=0.25, Sheen_Weight=0.1)
    if worn and kind in ("horn", "pearl"):
        s.surface(Roughness=s.math("ADD", 0.24, marks), Normal=scratched)
    return s.material


# --- fabrics:end ---



# ----- curves in flat metres -------------------------------------------------------


def bez(*p, n=80):
    p = np.asarray(p, float)
    t = np.linspace(0, 1, n)[:, None]
    if len(p) == 2:
        return p[0] + t * (p[1] - p[0])
    return ((1 - t) ** 3) * p[0] + 3 * t * (1 - t) ** 2 * p[1] + 3 * t * t * (1 - t) * p[2] + t**3 * p[3]


def join(*c):
    return np.vstack([c[0]] + [q[1:] for q in c[1:]])


def arc(c):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]


def length(c):
    return float(arc(c)[-1])


def at(c, s):
    d = arc(c)
    return np.stack([np.interp(s, d, c[:, k]) for k in (0, 1)], -1)


def split(c, s):
    d = arc(c)
    p = at(c, s)
    return np.vstack([c[d < s - 1e-9], p]), np.vstack([p, c[d > s + 1e-9]])


def resample(c, n):
    return at(c, np.linspace(0, length(c), n + 1))


M = np.array((-1.0, 1.0))


def mirror(c):
    return c[::-1] * M


def inside(p, poly):
    x, y = p[:, 0], p[:, 1]
    r = np.zeros(len(p), bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, 0)):
        if y0 != y1:
            r ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return r


def edge_dist(p, poly):
    d = np.full(len(p), 9.0)
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        e = b - a
        t = np.clip(((p - a) @ e) / max(e @ e, 1e-18), 0, 1)
        d = np.minimum(d, np.linalg.norm(p - a - t[:, None] * e, axis=1))
    return d


def edges_of(f):
    return np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)


class Cut:
    """A flat piece: named edges that run round it counter-clockwise, as (name, curve, cells). The two edges of a
    seam are given the same number of cells, so that they are sewn vertex to vertex."""

    def __init__(self, name, edges, h, lines=(), dart=None):
        from mathutils.geometry import delaunay_2d_cdt

        self.name, self.runs, ring = name, {}, []
        for key, curve, *cells in edges:
            pts = resample(curve, cells[0] if cells else max(2, round(length(curve) / h)))
            start = len(ring)
            ring += list(pts[:-1])
            self.runs[key] = list(range(start, start + len(pts)))
        n = len(ring)
        ring = np.array(ring)
        for r in self.runs.values():
            r[-1] %= n
        fixed, tied = (
            list(ring),
            [(i, (i + 1) % n) for i in range(n)],
        )  # a line drawn on the piece: a fold, or where another piece is sewn on
        for key, pts in lines:
            run = []
            for p in pts:
                near = np.linalg.norm(np.array(fixed) - p, axis=1)
                k = int(near.argmin())
                if near[k] > 1e-6:
                    k = len(fixed)
                    fixed.append(np.asarray(p, float))
                run.append(k)
            self.runs[key] = run
            tied += list(zip(run[:-1], run[1:]))
        hole = None
        if dart is not None:  # cut open from tip to tip: its two sides are sewn together
            a, b = dart
            k = len(fixed)
            fixed += [np.asarray(p, float) for p in (*a, *b[1:-1])]
            one = list(range(k, k + len(a)))
            two = [one[0], *range(k + len(a), k + len(a) + len(b) - 2), one[-1]]
            self.runs["dart_a"], self.runs["dart_b"] = one, two
            hole = np.vstack([a, b[-2:0:-1]])
            for run in (one, two):
                tied += list(zip(run[:-1], run[1:]))
        drawn = np.array(fixed)
        nd = len(drawn)
        lo, hi = ring.min(0), ring.max(0)
        dy = h * math.sqrt(3) / 2
        cx = (lo[0] + hi[0]) / 2
        nx, ny = int((hi[0] - lo[0]) / h / 2) + 2, int((hi[1] - lo[1]) / dy) + 1
        hexa = np.array(
            [(cx + (i + 0.5 * (j % 2)) * h, lo[1] + j * dy) for j in range(ny + 1) for i in range(-nx, nx + 1)]
        )
        hexa = hexa[inside(hexa, ring)]
        hexa = hexa[edge_dist(hexa, ring) > 0.55 * h]
        for a, b in tied[n:]:
            hexa = hexa[edge_dist(hexa, drawn[[a, b]]) > 0.55 * h]
        if hole is not None:
            hexa = hexa[~inside(hexa, hole)]
        pts = np.vstack([drawn, hexa])
        for it in range(8):
            out = delaunay_2d_cdt([tuple(p) for p in pts], tied, [], 1, 1e-7)
            v = np.array([tuple(p) for p in out[0]])
            f = np.array(out[2])
            assert len(v) == len(pts) and np.allclose(v, pts, atol=1e-6), name
            if hole is not None:
                f = f[~inside(v[f].mean(1), hole)]
            if it == 7:
                break
            e = edges_of(f)
            e = np.vstack([e, e[:, ::-1]])
            s = np.zeros_like(v)
            c = np.zeros(len(v))
            np.add.at(s, e[:, 0], v[e[:, 1]])
            np.add.at(c, e[:, 0], 1)
            pts = v.copy()
            pts[nd:] = (s / np.maximum(c, 1)[:, None])[nd:]
        a = v[f[:, 1]] - v[f[:, 0]]
        b = v[f[:, 2]] - v[f[:, 0]]
        cr = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        f[cr < 0] = f[cr < 0][:, ::-1]
        self.uv, self.tri = v, f

    def place(self, xyz, flip):
        self.xyz = np.asarray(xyz)
        tri = self.tri[:, ::-1] if flip else self.tri
        m = bpy.data.meshes.new(self.name)
        o = bpy.data.objects.new(self.name, m)
        m.from_pydata([tuple(map(float, p)) for p in self.xyz], [], [tuple(map(int, t)) for t in tri])
        m.polygons.foreach_set("use_smooth", [True] * len(m.polygons))
        o["ppf_example"] = EXAMPLE
        bpy.context.scene.collection.objects.link(o)
        lay = m.uv_layers.new(name="Pattern")
        idx = np.empty(len(m.loops), int)
        m.loops.foreach_get("vertex_index", idx)
        lay.uv.foreach_set("vector", self.uv[idx].astype("f4").ravel())
        self.obj = o
        return self

    def press(self, shape=None):
        """The shape the iron leaves: the flat piece, with what is folded folded. Bending is measured from it."""
        f = np.c_[self.uv, 0 * self.uv[:, 0]] if shape is None else shape
        self.obj.shape_key_add(name="Basis")
        k = self.obj.shape_key_add(name="Pressed", from_mix=False)
        k.value = 0
        k.data.foreach_set("co", np.c_[f[:, 0], -f[:, 2], f[:, 1]].astype("f4").ravel())


def on_line(p, line):
    """Nearest points of a dense polyline: index, point, and the distance to the left of its direction."""
    i = np.array([int(((line - q) ** 2).sum(1).argmin()) for q in p])
    d = np.gradient(line, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    r = p - line[i]
    along = (r * d[i]).sum(1)
    foot = line[i] + along[:, None] * d[i]
    nl = np.c_[-d[i, 1], d[i, 0]]
    return i, foot, ((p - foot) * nl).sum(1)


class Sheet:
    """A placed piece as a map from the flat to space, continued straight on past its edges."""

    def __init__(self, uv, tri, xyz, out):
        self.uv, self.tri, self.xyz, self.out = uv, tri, xyz, out

    def __call__(self, q, lift=0.0):
        a, b, c = (self.uv[self.tri[:, k]] for k in range(3))
        cen = self.uv[self.tri].mean(1)
        r = np.empty((len(q), 3))
        lift = np.broadcast_to(lift, len(q))
        self.nor = np.empty((len(q), 3))
        self.jac = np.empty((len(q), 3, 2))
        for i, p in enumerate(q):
            near = np.argsort(((cen - p) ** 2).sum(1))[:14]
            best = None
            for k in near:
                m = np.stack([b[k] - a[k], c[k] - a[k]], 1)
                w = np.linalg.solve(m, p - a[k])
                low = min(w[0], w[1], 1 - w.sum())
                if best is None or low > best[0]:
                    best = (low, k, w, m)
            _, k, w, m = best
            t = self.xyz[self.tri[k]]
            e = np.stack([t[1] - t[0], t[2] - t[0]], 1)
            n = np.cross(e[:, 0], e[:, 1])
            n /= np.linalg.norm(n)
            n *= np.sign(n @ self.out(t.mean(0))) or 1
            r[i] = t[0] + e @ w + lift[i] * n
            self.nor[i] = n
            self.jac[i] = e @ np.linalg.inv(m)
        return r


# ----- measures from the body -------------------------------------------------------


def pchip(xs, ys):
    """A smooth curve through the points that does not overshoot: x -> y."""
    o = np.argsort(xs)
    x, y = np.asarray(xs, float)[o], np.asarray(ys, float)[o]
    h = np.diff(x)
    d = np.diff(y) / h
    m = np.zeros(len(x))
    for k in range(1, len(x) - 1):
        if d[k - 1] * d[k] > 0:
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
    m[0], m[-1] = d[0], d[-1]

    def f(q):
        q = np.asarray(q, float)
        k = np.clip(np.searchsorted(x, q) - 1, 0, len(h) - 1)
        t = (q - x[k]) / h[k]
        return (
            (2 * t**3 - 3 * t * t + 1) * y[k]
            + (t**3 - 2 * t * t + t) * h[k] * m[k]
            + (3 * t * t - 2 * t**3) * y[k + 1]
            + (t**3 - t * t) * h[k] * m[k + 1]
        )

    return f


def ease_in(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _wear(body, shirt, room=0.0015):
    """Measure and drape over the shirt from here on. Round its collar, whose leaf has an edge, a point is measured
    straight out from the skin, so the cloth is lifted over the leaf and not pushed off its edge."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    v = np.array([p.co[:] for p in shirt.data.vertices])
    shirt.data.calc_loop_triangles()
    f = np.array([t.vertices[:] for t in shirt.data.loop_triangles])
    skin = body.skin = getattr(body, "skin", body.bvh)  # the bare figure, also when a second layer goes on
    low = body.landmarks["neck_base_z"] - 0.10
    body.tris = np.vstack([body.tris, f + len(body.verts)])
    body.verts = np.vstack([body.verts, v])
    body.bvh = tree = BVHTree.FromPolygons(
        [tuple(p) for p in body.verts.tolist()], [tuple(t) for t in body.tris.tolist()]
    )

    def nearest(p):
        p = Vector(p)
        if p.z > low and abs(p.x) < 0.14:
            n = skin.find_nearest(p)[1]
            hit = tree.ray_cast(p + 0.03 * n, -n, 0.08)[0]
            if hit is not None:
                return np.array(hit) + room * np.array(n), np.array(n)
        q, n, _, d = tree.find_nearest(p)  # beside an edge the way out is away from it, not square to one of its faces
        if d > 1e-4:
            w = (p - q) / d
            side = w.dot(n)
            side = side if abs(side) > 0.3 else w.dot(skin.find_nearest(p)[1])
            n = w if side > 0 else -w
        return np.array(q), np.array(n)

    body.nearest = nearest


def shoulder_pad(body, name, m, tip, thick, x0=0.135, past=0.008, wide=0.055):
    """A felt wedge on the shoulder of side *m*: thin at the neck, *thick* at the shoulder point, where it ends."""
    from mathutils import Vector

    xs, ts = np.linspace(x0, tip + past, 15), np.linspace(-1, 1, 15)
    high = lambda x, y: body.bvh.ray_cast(Vector((m * x, y, 1.9)), Vector((0, 0, -1)), 0.6)[0]
    height = lambda x, y: (high(x, y) or Vector((0, 0, -9))).z
    ridge = [max(np.linspace(-0.06, 0.08, 57), key=lambda y: height(x, y)) for x in (x0, tip)]
    v = []
    for x in xs:
        yr = np.interp(x, (x0, tip), ridge)
        half = wide - 0.014 * (x - x0) / (tip + past - x0)
        up = thick * ease_in((x - x0) / (tip - 0.015 - x0)) * (1 - ts**2) * (1 - 0.6 * ease_in((x - tip) / past))
        for t, k in zip(ts, up):
            y = yr + half * t
            z = high(x, y).z
            v.append(((m * x, y, z + 0.0008), (m * x, y, z + 0.0030 + k)))
    v = np.array(v)
    n, r, k = len(ts), len(xs), len(v)
    f = []
    for i in range(r - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            f += [(a, d, c, b), (a + k, b + k, c + k, d + k)]
    rim = [i * n for i in range(r)] + [(r - 1) * n + j for j in range(1, n)]
    rim += [i * n + n - 1 for i in range(r - 2, -1, -1)] + [j for j in range(n - 2, 0, -1)]
    f += [(a, b, b + k, a + k) for a, b in zip(rim, rim[1:] + rim[:1])]
    o = trim(name, np.vstack([v[:, 0], v[:, 1]]).tolist(), [q if m > 0 else q[::-1] for q in f], (0.55, 0.53, 0.50), 0.95)
    body.worn.append(o)
    return o


class Tape:
    """Front and back profiles pulled tight over the shoulders of the dressed figure, in planes x = const."""

    def __init__(self, body, low):
        self.v, self.e, self.low, self.top = body.verts, edges_of(body.tris), low, body.landmarks["neck_base_z"]

    def line(self, x, sign):
        """(y, z) from height ``low`` up to the shoulder top, on the front (sign -1) or the back (+1)."""
        a, b = self.v[self.e[:, 0]], self.v[self.e[:, 1]]
        k = (a[:, 0] - x) * (b[:, 0] - x) < 0
        a, b = a[k], b[k]
        p = a + ((x - a[:, 0]) / (b[:, 0] - a[:, 0]))[:, None] * (b - a)
        p = p[p[:, 2] > self.low][:, 1:]
        p = (
            p[p[:, 1] < self.top + 0.030] if x > 0.094 else p[(p[:, 1] < self.top) & (p[:, 0] * sign > 0.045)]
        )  # inside the neck only the nape counts
        top = p[p[:, 1].argmax()]
        q = p[(p[:, 0] - top[0]) * sign >= 0]
        w = (q[:, 0] * sign).max() * sign
        r = np.array(
            _hull([tuple(t) for t in np.vstack([q, (w, self.low), (w, self.low - 0.3), (top[0], self.low - 0.3)])])
        )
        r = np.vstack([r[r[:, 1] > self.low + 1e-6], (w, self.low)])
        return r[np.argsort(r[:, 1])]


NAVY = (0.012, 0.017, 0.037)
FABRIC = dict(density=1.0, young=2000.0, poisson=0.4, bend=5.0, canvas=35.0, friction=0.20)


def suiting(obj, color):
    """Worsted wool: a fine twill drawn along the grain of each piece."""
    tailor_material(obj, color, 0.82, 0.06, 0.0)
    t = obj.data.materials[0].node_tree
    sh = t.nodes["Principled BSDF"]
    uv = t.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "Pattern"
    w = t.nodes.new("ShaderNodeTexWave")
    w.bands_direction = "DIAGONAL"
    w.inputs["Scale"].default_value = 520
    w.inputs["Distortion"].default_value = 0.6
    no = t.nodes.new("ShaderNodeTexNoise")
    no.inputs["Scale"].default_value = 420
    mix = t.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs[6].default_value = (*(0.62 * k for k in color), 1)
    mix.inputs[7].default_value = (*(1.15 * k for k in color), 1)
    add = t.nodes.new("ShaderNodeMath")
    add.operation = "MULTIPLY_ADD"
    add.inputs[1].default_value = 0.6
    bump = t.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.0004
    L = t.links.new
    for q in (w, no):
        L(uv.outputs[0], q.inputs["Vector"])
    L(w.outputs["Fac"], add.inputs[0])
    L(no.outputs[0], add.inputs[2])
    L(add.outputs[0], mix.inputs[0])
    L(mix.outputs[2], sh.inputs["Base Color"])
    L(add.outputs[0], bump.inputs["Height"])
    L(bump.outputs[0], sh.inputs["Normal"])


def trim(name, verts, faces, color, rough):
    m = bpy.data.meshes.new(name)
    m.from_pydata(verts, [], faces)
    o = bpy.data.objects.new(name, m)
    bpy.context.scene.collection.objects.link(o)
    o["ppf_example"] = EXAMPLE
    m.polygons.foreach_set("use_smooth", [True] * len(m.polygons))
    tailor_material(o, color, rough)
    return o


def button(name, r, color=(0.018, 0.014, 0.012)):
    """A four-hole horn button, turned: its axis is z and its back lies on z = 0."""
    prof = np.array(
        (
            (0, 0.0014),
            (0.42, 0.0014),
            (0.62, 0.0018),
            (0.80, 0.0030),
            (0.93, 0.0029),
            (1.0, 0.0020),
            (0.98, 0.0010),
            (0.85, 0),
        )
    )
    n = 36
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    v = [(r * p * math.cos(t), r * p * math.sin(t), z) for p, z in prof for t in a]
    f = [
        (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
        for i in range(len(prof) - 1)
        for j in range(n)
    ]
    o = trim(name, v, [q[::-1] for q in f], color, 0.32)
    v, f = [], []
    for sx in (-1, 1):  # the thread through the holes
        for k in range(2):
            v += [
                (sx * r * 0.20 + (k * 2 - 1) * r * 0.06, -r * 0.22, 0.0017),
                (sx * r * 0.20 + (k * 2 - 1) * r * 0.06, r * 0.22, 0.0017),
            ]
        b = len(v) - 4
        f.append((b, b + 2, b + 3, b + 1))
    th = trim(name + " thread", v, f, (0.05, 0.06, 0.09), 0.8)
    th.parent = o
    return o


def buttonhole(name, length_, wide=0.0016):
    n = 40
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring = lambda r, z: [
        (math.copysign(length_ / 2, math.cos(t)) * (abs(math.cos(t)) > 1e-9) + r * math.cos(t), r * math.sin(t), z)
        for t in a
    ]
    v = ring(wide, 0) + ring(wide * 0.8, 0.0007) + ring(wide * 0.25, 0.0004)
    return trim(
        name,
        v,
        [
            (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
            for i in range(2)
            for j in range(n)
        ]
        + [tuple(range(2 * n, 3 * n))],
        (0.006, 0.008, 0.018),
        0.8,
    )


def near_three(cut, spot, reach=0.011):
    """Three points of the cloth about *reach* from a flat point, a third of a turn apart."""
    for r in reach * 1.3 ** np.arange(12):
        t = [
            int(np.argmin(((cut.uv - spot - r * np.array((math.cos(a), math.sin(a)))) ** 2).sum(1)))
            for a in (math.pi / 2, math.pi * 7 / 6, math.pi * 11 / 6)
        ]
        (ax, ay), (bx, by) = cut.uv[t[1]] - cut.uv[t[0]], cut.uv[t[2]] - cut.uv[t[0]]
        if abs(ax * by - ay * bx) > 0.5 * r * r:
            break
    return t


def fasten(obj, cut, spot, m, lift, turn=0.0):
    """Hang a trimming on three points of a piece round a flat point: it goes where the cloth goes, and lies on a dimple, not in it."""
    from mathutils import Matrix

    t = near_three(cut, spot)
    q = cut.uv[t]
    x = cut.xyz[t]
    jac = np.stack([x[1] - x[0], x[2] - x[0]], 1) @ np.linalg.inv(np.stack([q[1] - q[0], q[2] - q[0]], 1))
    p = x[0] + jac @ (spot - q[0])
    ex = jac[:, 0] / np.linalg.norm(jac[:, 0])
    ez = np.cross(jac[:, 0], jac[:, 1]) * m
    ez /= np.linalg.norm(ez)
    ey = np.cross(ez, ex)
    c, s_ = math.cos(turn), math.sin(turn)
    ex, ey = c * ex + s_ * ey, c * ey - s_ * ex
    want = Matrix(np.vstack([np.c_[ex, ey, ez, p + lift * ez], (0, 0, 0, 1)]).tolist())
    obj.parent = cut.obj
    obj.parent_type = "VERTEX_3"
    obj.parent_vertices = [int(k) for k in t]
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    obj.matrix_basis = obj.matrix_world.inverted() @ want


# n is the number of cells in 0.6 m of cloth (48: 1.25 cm; sleeves and back are finer). The Examples panel populates the default; the rig builds a
# small n from ARGS in scenarios/bl_blender_examples.py and the small dict of bl_mcp_examples_bounded.py.
LIMITS = {"n": (16, 56)}


def check(n: int, frame_count: int, **_):
    """Refuse a frame count below one before anything is cleared."""
    if frame_count < 1:
        raise ValueError(f"frame_count must be at least 1, got {frame_count!r}")


def build(n: int = 48, frame_count: int = 150):
    """Tailored jacket.

    A navy single-breasted sack jacket drafted as flat pattern pieces to the figure's measures: fronts with notch
    lapels turned on the roll line, side panels, a back with a centre vent, two-piece set-in sleeves with cap ease,
    shoulder pads, a two-part collar, flap pockets and a breast welt. The figure wears a shirt, trousers and shoes
    and lowers its arms once the jacket is sewn. Solve and fetch take about 7 minutes on a busy 32-core CPU.
    """
    check(n, frame_count)
    # Ease over the body, in metres of girth, and where the shaping goes.
    waist_ease = 0.150
    hip_ease = 0.185
    arm_ease = 0.068
    dart = 0.019  # width of the front dart at the waist
    back_w = 0.2215  # width of the back panel at the chest
    back_arm = 0.002  # extra width in the back of the sleeve
    hem_in = 0.010  # the half hem closes in under the seat by this
    f_waist = 0.277  # the front side seam's share of the waist shaping
    s_waist = 0.476  # the side panel's
    f_hip = 0.28  # and of the hip
    s_hip = 0.52
    cb_low = 0.010  # the centre back comes in by this from the waist down
    cb_waist = 0.003  # and this much more at the waist
    # Shoulders, armhole and sleeve.
    tip = 0.213  # shoulder point from the centre front
    back_ease = 0.022  # the back shoulder is longer, for the blades
    across = 0.200  # half the width across the back
    scye = 0.025  # the armhole ends this far below the armpit
    lift_neck = 0.016  # room over the shoulder at the neck, front
    lift_back = 0.015  # and back
    lift_tip = 0.006  # and at the shoulder point, over the pad
    pad = 0.010  # thickness of the shoulder pad at the shoulder point
    balance = 0.010  # front length against the back
    swing = 0.015  # the front leans to the centre: the neck point lower, the shoulder point higher by half of this
    neck = 0.098  # the neck point from the centre: outside the shirt collar
    nape_up = 0.014  # the back neck is this much higher in the middle
    stay = 0.13  # the canvas of the back starts this far above the chest line
    cap_ease = 0.010  # the sleeve cap is longer than the armhole by this share: more would buckle once the arm hangs
    pitch = 0.018  # the sleeve turns forward by this
    drop_more = 0.026
    sleeve_more = 0.012  # the sleeve is longer than the arm by this: it breaks at the elbow
    elbow = 0.30  # the sleeve bends over this length
    flex = 6.5  # degrees the forearm comes forward
    # Lapel and collar.
    roll_in = 0.020  # the roll line ends this far inside the neck point
    gorge_drop = 0.112  # the gorge starts this far down the roll line
    gorge = 32.0  # its slope in degrees
    lapel = 0.086  # width along the gorge
    notch = 0.038  # depth of the notch
    notch_open = 68.0  # its opening in degrees
    collar_end = 0.036
    stand = 0.030  # height of the collar stand at the back
    fall = 0.044  # and of the fall
    lean = 36.0  # degrees the fall opens out over the stand
    stand_in = 15.0  # degrees the stand closes in round the neck
    lean_side = 0.55  # the stand leans back by this at the side
    lean_back = 0.20  # and at the back
    press = 165.0  # degrees the lapel is pressed over
    lapel_lift = 0.005
    # The start pose and the seams.
    lay = 0.0055  # the two fronts are this far apart where they lap
    coarse = 4.5  # a coarse net starts further off the figure
    stitch = 4.0  # stiffness of the stitches
    strain = 8.0  # strain limit of the cloth in percent
    # Canvas, net and motion.
    edge_canvas = 0.07
    chest_canvas = -0.10
    head = 1.0  # stiffness of the sleeve head against the canvas
    head_low = 0.095  # it reaches this far down from the top of the cap
    fine = 0.68  # cells of the sleeves and the back against the rest: they fold most
    begin = 40  # the garment is sewn and settled by this frame
    motion = 50  # and the figure moves into its stand over so many
    solver = _resolve_solver()
    solver.clear()
    _remove_example_data()
    h = 0.6 / n
    h_f = h * fine
    sag = max(0.0, h * h - 0.016**2) * coarse
    more = fine**-1.5  # a finer piece takes more rounds to settle
    body = build_body("male", name="Figure")
    body.obj["ppf_example"] = EXAMPLE
    figure = solver.create_group("Figure", "STATIC")
    figure.add(body.obj.name)
    for o in ((shirt := body.shirt()), body.trousers()):
        o["ppf_example"] = EXAMPLE
        figure.add(o.name)
    body.shoes()["ppf_example"] = EXAMPLE
    studio(body.height, detail=(0.12, -0.12, 1.30), dark=True)
    L = body.landmarks
    S, E, W = (np.asarray(L[k], float) for k in ("shoulder_r", "elbow_r", "wrist_r"))
    CZ = L["armpit_z"] - scye
    vw, vh, v0 = L["waist_z"] - CZ, L["hip_z"] - CZ, L["crotch_z"] - 0.015 - CZ
    chest, waist = body.circumference(L["bust_z"]), body.circumference(L["waist_z"])
    hip = max(body.circumference(z) for z in np.linspace(L["crotch_z"] + 0.03, L["high_hip_z"], 9))
    arm = 0
    for t in (0.4, 0.5, 0.6):
        ring = np.array([body.limb(S, E, t, a)[0] for a in np.linspace(0, 2 * math.pi, 60, endpoint=False)])
        arm = max(arm, length(np.vstack([ring, ring[:1]])))
    G, WG, HG, bw, cw = (chest + 0.13) / 2, (waist + waist_ease) / 2, (hip + hip_ease) / 2, arm + arm_ease, 0.285
    _wear(body, shirt)
    pads = [shoulder_pad(body, "Shoulder pad " + t, m, tip, pad) for t, m in (("r", 1), ("l", -1))]
    for o in pads:
        figure.add(o.name)
        _wear(body, o)
    # ----- the block, half a jacket. s runs from the centre front (0) to the centre back (G), v up from the chest line.
    xf = 0.215
    xb = G - back_w  # front and side-panel seam, side-panel and back seam, on the chest line
    lv = [v0, vh, vw, 0.02, 0.06, 0.3]
    out = WG - G
    hp = HG - G
    hem = hp - hem_in  # what the waist loses and the hips gain, shared over the seams; the hem closes in under the seat

    def eased(f, width=0.030):
        """The same curve without a corner at the waist: a seam is pressed in one sweep."""
        v = np.linspace(v0, 0.4, 400)
        d = (v[:, None] - np.linspace(v0 - 0.1, 0.5, 700)[None]) / width
        q = np.linspace(v0 - 0.1, 0.5, 700)
        f_ = np.interp(q, v, f(v))
        w = np.exp(-0.5 * d * d)
        g = (w * f_).sum(1) / w.sum(1)
        hold = ease_in(-v / 0.05)
        g = g * hold + f(v) * (1 - hold)
        return lambda u: np.interp(u, v, g)

    fr = eased(
        pchip(lv, [xf + f_hip * hem + 0.003, xf + f_hip * hp + 0.002, xf + f_waist * out, xf, xf, xf])
    )  # the front's side edge
    fr_net, vp = fr, vw - 0.080
    dv = (
        vp + max(0.016, 0.8 * h),
        vw,
        -0.055,
    )  # a dart from under the chest to just over the pocket takes in most of the front's waist
    dw = lambda v: np.maximum(pchip(dv, [0, dart, 0])(np.clip(v, dv[0], dv[2])), 0)
    fr = lambda v: fr_net(v) + dw(v)
    wid = eased(
        pchip(
            lv,
            [
                xb - xf + s_hip * hem + 0.006,
                xb - xf + s_hip * hp + 0.006,
                xb - xf + s_waist * out,
                xb - xf,
                xb - xf,
                xb - xf,
            ],
        )
    )  # the side panel's width
    cb = eased(
        lambda v: np.interp(v, [v0, vh, vw, 0.20, 0.4], [cb_low, cb_low, cb_low + cb_waist, 0, 0])
    )  # the centre back seam: in at the waist, and from there straight up to the neck, so the back lies flat between the blades
    half = eased(pchip(lv, [HG - hem_in, HG, WG, G, G, G]))
    bk = lambda v: half(v) - fr_net(v) - wid(v) + cb(v)  # the back's side edge, from the straight centre line
    half_cut = lambda v: fr(v) + wid(v) + bk(v) - cb(v)
    tape = Tape(body, CZ)
    up = lambda x, sg, more: length(tape.line(x, sg)) + more
    xn = neck
    tb = tip + back_ease
    nf, nb, sf, sb = (
        up(xn, -1, lift_neck) + balance,
        up(xn, 1, lift_back),
        up(tip - 0.012, -1, lift_tip),
        up(tip - 0.012, 1, lift_tip),
    )
    drop_tip = math.tan(math.radians(18)) * 0.012
    sf += swing / 2 - drop_tip
    nf -= swing / 2
    sb -= drop_tip + math.tan(math.radians(18)) * back_ease
    # The armhole is one curve over front, side panel and back, so that it runs on across the seams.
    aF, aB = np.array((0.180, 0.085)), np.array((G - across, 0.095))
    low = np.array(((xf + xb) / 2 - 0.008, 0.0))
    PF, PB, NF, NB = np.array((tip, sf)), np.array((G - tb, sb)), np.array((xn, nf)), np.array((G - xn, nb))

    def off(p, q):  # square to the shoulder seam, down into the armhole
        d = (q - p) / np.linalg.norm(q - p)
        d = np.array((d[1], -d[0]))
        return d * -np.sign(d[1])

    hole_f = join(
        bez(low, low - (0.045, 0), aF - (0, 0.050), aF), bez(aF, aF + (0, 0.045), PF + 0.05 * off(PF, NF), PF)
    )
    hole_b = join(
        bez(low, low + (0.045, 0), aB - (0, 0.055), aB), bez(aB, aB + (0, 0.045), PB + 0.05 * off(PB, NB), PB)
    )
    cross = lambda c, x: float(arc(c)[int(np.argmax(abs(c[:, 0] - low[0]) >= abs(x - low[0])))])
    whole = join(hole_f[::-1], hole_b)
    T = length(whole)
    ua = T / 2 + pitch
    at_low = length(hole_f)
    s_fs, s_bs = at_low - cross(hole_f, xf), at_low + cross(hole_b, xb)
    fs, bs = at(whole, s_fs), at(whole, s_bs)
    # ----- the sleeve
    Q = 0.30
    qb, qc = Q * bw, Q * cw
    wf_, wb_ = bw / 2, bw / 2 + back_arm

    def cap(H):
        f = join(
            bez((-wf_, 0), (-wf_ + 0.055, 0.0), (-bw / 4 - 0.030, 0.46 * H), (-bw / 4, 0.62 * H)),
            bez((-bw / 4, 0.62 * H), (-bw / 4 + 0.025, 0.76 * H), (-0.05, H), (0, H)),
        )
        b = join(
            bez((wb_, 0), (wb_ - 0.050, 0.0), (bw / 4 + 0.030, 0.50 * H), (bw / 4, 0.66 * H)),
            bez((bw / 4, 0.66 * H), (bw / 4 - 0.025, 0.80 * H), (0.05, H), (0, H)),
        )
        return f, b

    lo, hi = 0.05, 0.24
    for _ in range(50):
        H = (lo + hi) / 2
        f, b = cap(H)
        if length(f) + length(b) < T * (1 + cap_ease):
            lo = H
        else:
            hi = H
    cut_at = lambda c: float(np.interp(qb, np.sort(abs(c[:, 0])), arc(c)[np.argsort(abs(c[:, 0]))]))
    (f_lo, f_hi), (b_lo, b_hi) = split(f, cut_at(f)), split(b, cut_at(b))
    KU = 1.004  # the under sleeve goes in almost flat; the ease is over the top
    s_f, s_b = ua - length(f_lo) / KU, ua + length(b_lo) / KU  # where the sleeve's seams meet the armhole
    assert s_f < s_fs < s_bs < s_b, (s_f, s_fs, s_bs, s_b)
    top = join(f_hi, b_hi[::-1])
    f_hi, b_hi = split(top, length(top) * s_f / (s_f + T - s_b))
    b_hi = b_hi[::-1]
    under = join(
        (f_lo + (wf_, 0))[::-1], b_lo - (wb_, 0)
    )  # from the front seam round the bottom to the back seam; u falls
    seg = lambda c, a, b: split(split(c, b)[0], a)[1] if a > 1e-9 else split(c, b)[0]
    La = np.linalg.norm(E - S)
    SL = La + np.linalg.norm(W - E) + 0.015 + sleeve_more
    foot = H - SL
    n_of = lambda *c, h=h: max(3, round(sum(map(length, c)) / len(c) / h))
    # ----- the pieces
    vv = lambda a, b: np.linspace(a, b, 60)
    top_f, top_b = fs[1], bs[1]
    e_front = np.c_[fr(vv(v0, top_f)), vv(v0, top_f)]
    e_side_f = np.c_[0 * vv(v0, top_f), vv(v0, top_f)]
    e_side_b = np.c_[wid(vv(v0, top_b)), vv(v0, top_b)]
    e_back = np.c_[bk(vv(v0, top_b)), vv(v0, top_b)]
    # The side panel carries half of its own shaping on each edge, so neither seam sits on a corner.
    mid = lambda v: (wid(0) - wid(v)) / 2
    e_side_f[:, 0] = mid(e_side_f[:, 1])
    e_side_b[:, 0] = mid(e_side_b[:, 1]) + wid(e_side_b[:, 1])
    N1, N2, NH = (
        n_of(e_front, e_side_f),
        n_of(e_side_b, e_back, h=h_f),
        n_of(np.array((NF, PF)), np.array((NB - (0, 0), PB))),
    )
    A = {
        k: n_of(seg(whole, *r), h=h_f)
        for k, r in dict(
            hi_f=(0, s_f), lo_f=(s_f, s_fs), mid=(s_fs, s_bs), lo_b=(s_bs, s_b), hi_b=(s_b, T - 1e-9)
        ).items()
    }
    LAP, brk, corner = 0.018, -0.170, 0.068  # the button stance, where the front opens, the cutaway
    edge = np.array((-LAP, brk))
    sweep = join(
        bez((-LAP, brk - 0.06), (-LAP, brk - 0.17), (0.004, v0 + 0.12), (0.022, v0 + 0.07)),
        bez((0.022, v0 + 0.07), (0.036, v0 + 0.031), (corner - 0.012, v0), (corner + 0.035, v0)),
    )
    # The lapel is one with the front and turns over the roll line, from the top button to a point inside the neck.
    unit = lambda a: np.array((math.cos(math.radians(a)), math.sin(math.radians(a))))
    ds = (NF - PF) / np.linalg.norm(NF - PF)
    K = NF + roll_in * ds
    rd = (K - edge) / np.linalg.norm(K - edge)
    rn = np.array((-rd[1], rd[0]))
    fold_v = lambda a: a - 2 * (a @ rn)[..., None] * rn if np.ndim(a) > 1 else a - 2 * (a @ rn) * rn
    fold = lambda p: edge + fold_v(p - edge)
    Gc = NF - gorge_drop * rd
    gf = fold_v(unit(-gorge))
    X = Gc - ((Gc - edge) @ rn) / (gf @ rn) * gf
    T_ = X + lapel * gf
    N_ = X + (lapel - notch) * gf
    nk = dict(
        neck_f=n_of(np.array((NF, Gc))),
        neck_in=max(1, round(float(np.linalg.norm(X - Gc)) / h)),
        gorge=max(2, round((lapel - notch) / h)),
    )
    roll_pts = resample(bez(X, edge), round(float(np.linalg.norm(X - edge)) / h))
    kp = int(np.argmin(abs(resample(e_front, N1)[:, 1] - vp)))
    pf1, ps1 = resample(e_front, N1)[kp], resample(e_side_f, N1)[kp]
    pf0 = np.array((0.105, pf1[1] + 0.002))
    wf = float(np.linalg.norm(pf1 - pf0))
    ws = 0.150 - wf
    pa, pb = max(2, round(wf / h)), max(2, round(ws / h))
    ps0 = ps1 + (ws, -0.001)
    wa, wb = np.array((0.078, -0.012)), np.array((0.164, 0.002))
    wn = np.array((-(wb - wa)[1], (wb - wa)[0])) / np.linalg.norm(wb - wa) * 0.024
    nw = max(3, round(0.087 / h)), max(1, round(0.024 / h))
    welt_pts = join(resample(bez(wa + wn, wa), nw[1]), resample(bez(wa, wb), nw[0]), resample(bez(wb, wb + wn), nw[1]))
    front_edges = [
        ("hem", bez((corner + 0.035, v0), (float(fr(v0)), v0))),
        ("side", e_front, N1),
        ("arm_lo", seg(whole, s_f, s_fs)[::-1], A["lo_f"]),
        ("arm_hi", seg(whole, 0, s_f)[::-1], A["hi_f"]),
        ("shoulder", bez(PF, NF), NH),
        ("neck_f", bez(NF, Gc), nk["neck_f"]),
        ("neck_in", bez(Gc, X), nk["neck_in"]),
        ("gorge", bez(X, N_), nk["gorge"]),
        ("notch", bez(N_, T_)),
        ("lapel", bez(T_, T_ - 0.11 * rd + 0.002 * rn, edge + 0.17 * rd + 0.030 * rn, edge)),
        ("edge", join(bez(edge, (-LAP, brk - 0.06)), sweep)),
    ]
    front_lines = [("roll", roll_pts), ("pocket", resample(bez(pf0, pf1), pa))]
    dvv = np.linspace(dv[2], dv[0], n_of(np.c_[vv(*dv[::2]) * 0, vv(*dv[::2])]) + 1)
    darts = [np.c_[0.112 + k * dw(dvv) / 2, dvv] for k in (1, -1)]
    turn = lambda c: (
        np.array((G, 0)) - c * (1, -1)
    )  # half-block coordinates to the back's own, from the centre back line
    vent = v0 + 0.215
    cbl = lambda a, b: np.c_[cb(vv(a, b)), vv(a, b)]
    sn = np.array((xn, nb))
    nape = np.array((float(cb(nb - 0.055)), up(0.001, 1, nape_up)))
    neck_b = bez(sn, sn - (0.004, 0.012), nape + (0.045, 0), nape)
    nkb = n_of(neck_b)

    def back_edges(under_lap):
        r = [
            ("hem", bez((float(cb(v0)), v0), (float(bk(v0)), v0))),
            ("side", e_back, N2),
            ("arm_lo", turn(seg(whole, s_bs, s_b)), A["lo_b"]),
            ("arm_hi", turn(seg(whole, s_b, T)), A["hi_b"]),
            ("shoulder", bez((tb, sb), sn), NH),
            ("neck", neck_b, nkb),
            ("cb", cbl(vent, nape[1])[::-1], n_of(cbl(vent, nape[1]), h=h_f)),
        ]
        e = cbl(v0, vent)[::-1]
        if under_lap:  # the vent's underlap
            x0, xv = e[-1, 0], e[0, 0]
            r[0] = ("hem", bez((x0 - 0.040, v0), (float(bk(v0)), v0)))
            r.append(
                (
                    "vent",
                    join(
                        bez((xv, vent), (xv - 0.040, vent - 0.020)), bez((xv - 0.040, vent - 0.020), (x0 - 0.040, v0))
                    ),
                )
            )
        else:
            r.append(("vent", e))
        return r

    def flipped(edges):
        return [(k, mirror(c), *m) for k, c, *m in edges[::-1]]

    side_edges = [
        ("hem", np.vstack([e_side_f[0], e_side_b[0]])),
        ("back", e_side_b, N2),
        ("arm", (seg(whole, s_fs, s_bs) - (xf, 0))[::-1], A["mid"]),
        ("front", e_side_f[::-1], N1),
    ]
    # ----- the start: every ring of the jacket stands evenly off the figure, all its seams nearly closed
    zz = np.linspace(v0 - 0.01, 0, 45)
    th = np.linspace(-math.pi / 2, math.pi / 2, 361)
    dirs2 = np.c_[np.cos(th), np.sin(th)]
    sup = []
    GAP = 0.0074 + 0.4 * sag
    for v in zz:
        p = np.vstack([np.asarray(l)[:, :2] for l in body.loops(CZ + v) if abs(np.asarray(l)[:, 0]).max() < 0.24])
        p = np.vstack([p, p * (-1, 1)])
        sup.append((dirs2 @ p.T).max(1))
    sup = np.array(sup)
    for _ in range(12):
        sup[1:-1] = (sup[:-2] + 2 * sup[1:-1] + sup[2:]) / 4
    for _ in range(30):
        sup = np.c_[sup[:, :1], (sup[:, :-2] + 2 * sup[:, 1:-1] + sup[:, 2:]) / 4, sup[:, -1:]]
    k = int(np.argmin(abs(zz - vh)))
    sup[:k] = np.maximum(sup[:k], sup[k])  # below the seat it hangs
    for _ in range(25):
        sup = np.vstack([sup[:1], (sup[:-2] + 2 * sup[1:-1] + sup[2:]) / 4, sup[-1:]])
    rings = []
    for v, s0 in zip(zz, sup):
        d = 0.01
        for _ in range(12):
            r = s0 + d
            dr = np.gradient(r, th)
            p = r[:, None] * dirs2 + dr[:, None] * np.c_[-np.sin(th), np.cos(th)]
            p[0, 0] = p[-1, 0] = 0
            d += (float(half_cut(v)) + 2.5 * GAP - length(p)) / math.pi
        rings.append(resample(p, 400))
    rings = np.array(rings)

    def on_ring(s, v, lift=0.0):
        """Point at arc length *s* from the centre front on the ring at height *v*, *lift* outside it; s < 0 is past the centre."""
        t = np.clip((np.minimum(v, 0) - zz[0]) / (zz[-1] - zz[0]), 0, 1) * (len(zz) - 1)
        i = np.minimum(t.astype(int), len(zz) - 2)
        w = (t - i)[:, None]
        full = half_cut(np.minimum(v, 0)) + 2.5 * GAP
        past, end = s < 0, s > full
        q = np.where(past, -s, np.where(end, 2 * full - s, s)) / full * 400
        j = np.clip(q.astype(int), 0, 399)
        g = (q - j)[:, None]
        pt = lambda i, j: rings[i, j]
        lerp = lambda j: pt(i, j) * (1 - w) + pt(i + 1, j) * w
        a, b = lerp(j), lerp(j + 1)
        p = a + g * (b - a)
        d = b - a
        nrm = np.c_[d[:, 1], -d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
        m = np.where(past | end, -1.0, 1.0)[:, None] * (1, 0) + (0, 1)
        return (p + nrm * np.asarray(lift).reshape(-1, 1)) * m

    paths = {}

    def path(x, sg):
        key = (round(x, 3), sg)
        if key not in paths:
            r = tape.line(max(key[0], 0.001), sg)
            r = resample(r, 80)
            d = np.gradient(r, axis=0)
            nr = np.c_[d[:, 1], -d[:, 0]] * -sg * -1
            nr /= np.linalg.norm(nr, axis=1)[:, None]
            nr *= np.where((nr[:, :1] * sg + nr[:, 1:]) >= 0, 1, -1)
            r = r + nr * np.linspace(0.020, 0.009, 81)[:, None]
            r[-1, 0] = max(r[-1, 0] * sg, (r[-1, 0]) * sg) * sg
            paths[key] = r
        return paths[key]

    ridge = lambda x: np.interp(x, [xn, 0.213], [0.018, 0.008])

    def settle(cut, p, v, sg, only=None):
        """Bring the edges above the chest line to their cut lengths, off the figure."""
        e = edges_of(cut.tri)
        e = e if only is None else e[only[e].all(1)]
        L0 = np.linalg.norm(cut.uv[e[:, 0]] - cut.uv[e[:, 1]], axis=1)
        high, home = v > 0.01, p.copy()
        w = np.ones(len(p))
        cnt = np.maximum(np.bincount(e.ravel(), minlength=len(p)), 1)
        ws = np.maximum(w[e[:, 0]] + w[e[:, 1]], 1e-9)
        hold = np.where(high & (sg != 0), 0, 0.003)[:, None]
        rim = np.array(cut.runs.get("shoulder", []), int)
        goal = p[rim].copy()
        cb_ = np.array(cut.runs.get("cb", []), int)
        for it in range(round(900 * more)):
            d = p[e[:, 1]] - p[e[:, 0]]
            l = np.linalg.norm(d, axis=1)
            c = ((l - L0) / l / ws)[:, None] * d
            q = np.zeros_like(p)
            np.add.at(q, e[:, 0], c * w[e[:, 0], None])
            np.add.at(q, e[:, 1], -c * w[e[:, 1], None])
            p = p + 1.3 * q / cnt[:, None] * 1.5
            if it < 500:
                p += hold * (home - p)
            if it < 300:
                p[rim] += 0.05 * (goal - p[rim])
            p[rim, 1] = (
                np.minimum(p[rim, 1], goal[:, 1] + 0.002) if sg < 0 else np.maximum(p[rim, 1], goal[:, 1] - 0.002)
            )
            if len(cb_):
                p[cb_, 0] = np.where(high[cb_], 0.0023, p[cb_, 0])
            if it % 20 == 19:
                for i in range(len(p)) if only is None else np.where(only)[0]:
                    a, n = body.nearest(p[i])
                    g = float((p[i] - a) @ n)
                    if g < 0.005 + sag:
                        p[i] = p[i] + (0.005 + sag - g) * n
        return p

    def lay_on(uv, tri, x, free, under_v, under_t, out, gap, rounds=400):
        """Bring the free points of a sheet to their cut lengths, *gap* clear of the cloth they lie on."""
        from mathutils.bvhtree import BVHTree

        bed = BVHTree.FromPolygons([tuple(q) for q in under_v], [tuple(map(int, t)) for t in under_t])
        e = edges_of(tri)
        e = e[free[e].any(1)]
        L0 = np.linalg.norm(uv[e[:, 0]] - uv[e[:, 1]], axis=1)
        w = free.astype(float)
        cnt = np.maximum(np.bincount(e.ravel(), minlength=len(x)), 1)
        x = x.copy()
        for it in range(rounds):
            d = x[e[:, 1]] - x[e[:, 0]]
            l = np.linalg.norm(d, axis=1)
            c = ((l - L0) / l / (w[e[:, 0]] + w[e[:, 1]]))[:, None] * d
            g = np.zeros_like(x)
            np.add.at(g, e[:, 0], c * w[e[:, 0], None])
            np.add.at(g, e[:, 1], -c * w[e[:, 1], None])
            x = x + 1.6 * g / cnt[:, None]
            if it % 5 == 4:
                for k in np.where(free)[0]:
                    loc, n, *_ = bed.find_nearest(tuple(x[k]))
                    loc, n = np.array(loc), np.array(n)
                    n = n if n @ out(loc) > 0 else -n
                    s_ = float((x[k] - loc) @ n)
                    if s_ < gap[k]:
                        x[k] += (gap[k] - s_) * n
        return x

    def place(cut, around, v, x_of, sg, m, height, layer=None, folded=None):
        """Below the chest line on the rings; above it the cloth leans in over chest or blade to the shoulder."""
        s = around
        lf = 0 if layer is None else layer
        base = on_ring(s, v, lf)
        xyz = np.c_[base, CZ + v]
        for i in np.where(v > 1e-9)[0]:
            if sg == 0:
                continue
            x = x_of[i]
            q = path(float(np.clip(abs(x), xn if sg < 0 else 0, 0.200)), sg)
            xk = max(abs(x), xn)
            d = arc(q)
            t = v[i] * arc(path(float(min(xk, 0.200)), sg))[-1] / height(xk)
            k = int(min(np.searchsorted(d, t, side="right") - 1, 79))
            y, z = q[k] + (t - d[k]) / (d[k + 1] - d[k]) * (q[k + 1] - q[k])
            y = min(y, ridge(x) - 0.004) if sg < 0 else max(y, ridge(x) + 0.004) if x > xn else y
            w = ease_in(v[i] / 0.11)
            xyz[i] = (base[i, 0] * (1 - w) + x * w, base[i, 1] * (1 - w) + y * w, (CZ + v[i]) * (1 - w) + z * w)
        only = None if folded is None else ~folded
        xyz = settle(cut, xyz, v, sg, only)
        w = cut.uv * (m if sg < 0 or sg == 0 else -m, 1)
        cut.sheet = Sheet(
            w,
            cut.tri if only is None else cut.tri[only[cut.tri].all(1)],
            xyz,
            (lambda c: (0, -1.0, 0.3))
            if sg < 0
            else (lambda c: (0, 1.0, 0.3))
            if sg > 0
            else (lambda c: (c[0], c[1] - 0.015, 0)),
        )
        if folded is not None:
            cut.folded, cut.w = folded, w
            xyz = turn_lapel(cut, xyz)
        return cut.place(xyz * (m, 1, 1), flip=False)

    def turn_lapel(cut, xyz):
        w, folded = cut.w, cut.folded
        cut.sheet.xyz = xyz
        d = (w[folded] - edge) @ rn
        xyz[folded] = cut.sheet(fold(w[folded]), np.minimum(0.3 * d, lapel_lift + sag))
        need = np.zeros(len(xyz))
        need[folded] = np.minimum(0.25 * d, 0.004 + sag)
        xyz = lay_on(cut.uv, cut.tri, xyz, folded, xyz, cut.sheet.tri, cut.sheet.out, need)
        return xyz

    def close_shoulder(front, back, m, gap=0.009, clear=0.0035):
        """Front and back drawn together over the shoulder, both at their cut lengths, until the seam is nearly shut."""
        clear += sag
        nF = len(front.uv)
        x = np.vstack([front.xyz, back.xyz]) * (m, 1, 1)
        home = x.copy()
        uv = np.vstack([front.uv, back.uv])
        e = np.vstack([(lambda q: q[~front.folded[q].any(1)])(edges_of(front.tri)), edges_of(back.tri) + nF])
        L0 = np.linalg.norm(uv[e[:, 0]] - uv[e[:, 1]], axis=1)
        cnt = np.maximum(np.bincount(e.ravel(), minlength=len(x)), 1)
        live = np.r_[~front.folded, np.ones(len(back.uv), bool)]
        a = np.array(front.runs["shoulder"])
        b = np.array(back.runs["shoulder"]) + nF
        if np.linalg.norm(x[a[0]] - x[b[0]]) > np.linalg.norm(x[a[0]] - x[b[-1]]):
            b = b[::-1]
        hold = np.where(uv[:, 1] > 0.03, 0, 0.02)[:, None]
        cb_ = np.array(back.runs["cb"]) + nF
        cb_ = cb_[uv[cb_, 1] > 0.01]
        near = lambda u, q: int(np.argmin(np.linalg.norm(np.abs(u) - np.abs(q), axis=1)))
        ends = [near(front.uv, NF), near(back.uv, sn) + nF]
        for it in range(round(1800 * more)):
            last = it >= round(1500 * more)
            slack = 0.15 if last else 1  # at the end only what is stretched gives way
            d = x[e[:, 1]] - x[e[:, 0]]
            l = np.linalg.norm(d, axis=1)
            c = ((l - L0) * np.where(l > L0, 1, slack) / l / 2)[:, None] * d
            g = np.zeros_like(x)
            np.add.at(g, e[:, 0], c)
            np.add.at(g, e[:, 1], -c)
            x = x + 1.8 * g / cnt[:, None] + hold * (home - x)
            d = x[b] - x[a]
            l = np.linalg.norm(d, axis=1)
            c = (np.clip(l - gap, -0.001, 0 if last else 0.001) / l / 2 * 0.5)[:, None] * d
            x[a] += c
            x[b] -= c
            x[cb_, 0] = 0.0023
            x[ends, 0] = np.maximum(
                x[ends, 0], xn - (0.008 if last else 0.003)
            )  # the neck point stays where it was cut
            if it % 15 == 14:
                for k in np.where(live & (uv[:, 1] > 0))[0]:
                    s_, n = body.nearest(x[k])
                    g_ = float((x[k] - s_) @ n)
                    if g_ < clear:
                        x[k] += (clear - g_) * n
        front.xyz = turn_lapel(front, x[:nF]) * (m, 1, 1)
        back.sheet.xyz = x[nF:]
        back.xyz = x[nF:] * (m, 1, 1)
        for c in (front, back):
            c.obj.data.vertices.foreach_set("co", c.xyz.astype("f4").ravel())
            c.obj.data.update()

    hf = lambda x: np.interp(x, [xn, tip], [nf, sf])
    hb = lambda x: np.interp(x, [0, xn, tb], [nb, nb, sb])
    fronts, sides, backs = {}, {}, {}
    for t, m in (("r", 1), ("l", -1)):
        fl = front_lines + ([("welt", welt_pts)] if m > 0 else [])
        c = Cut(
            "Front_" + t,
            front_edges if m > 0 else flipped(front_edges),
            h,
            fl if m > 0 else [(k, q * (-1, 1)) for k, q in fl],
            [q * (m, 1) for q in darts],
        )
        u, v = c.uv.T
        u = u * m
        over = (lay if m > 0 else -lay) * (1 - ease_in((abs(u) - 0.02) / 0.05))
        past = (np.c_[u, v] - edge) @ rn
        fronts[t] = place(c, u, v, u, -1, m, hf, over, past > 1e-7)
        w = np.c_[u, v]
        g = np.c_[w, 0 * u]
        q = past > 1e-7
        g[q, :2] = (w[q] - past[q, None] * rn) - past[q, None] * math.cos(math.pi - math.radians(press)) * rn
        g[q, 2] = past[q] * math.sin(math.radians(press))
        fronts[t].flat = g * (m, 1, 1)
        pl = resample(bez(ps1, ps0), pb)
        c = Cut(
            "Side_" + t, side_edges if m > 0 else flipped(side_edges), h, [("pocket", pl if m > 0 else pl * (-1, 1))]
        )
        u, v = c.uv.T
        u = u * m
        sides[t] = place(c, fr(np.minimum(v, 0)) + GAP + u - mid(np.minimum(v, 0)), v, u, 0, m, None)
        be = back_edges(m < 0)
        c = Cut("Back_" + t, flipped(be) if m > 0 else be, h_f)
        u, v = c.uv.T
        u = u * -m
        full = half_cut(np.minimum(v, 0))
        lay_b = (
            (0.003 if m > 0 else -0.004)
            * (1 - ease_in((u - 0.03) / 0.05))
            * (v < vent + 0.03)
            * ease_in((vent + 0.03 - v) / 0.04)
        )
        backs[t] = place(c, full + 2 * GAP - (u - cb(v)), v, u + 0.0023, 1, m, hb, lay_b)
    for t, m in (("r", 1), ("l", -1)):
        close_shoulder(fronts[t], backs[t], m)
    # ----- the collar, drafted on the front's own neck and roll line: a stand that closes in round the neck, and a fall that opens out over it
    Lb = length(neck_b)
    w0 = float((edge - NF) @ rn)
    C0 = NF + w0 * rn
    norm = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)

    def run_on(start, total, turn_deg):
        """A curve that goes on from the roll line's direction and turns evenly by *turn_deg* to the left."""
        s_ = np.linspace(0, total, 200)
        a = math.atan2(rd[1], rd[0]) + math.radians(turn_deg) * s_ / total
        d = np.c_[np.cos(a), np.sin(a)]
        return start + np.vstack([(0, 0), np.cumsum((d[1:] + d[:-1]) / 2, 0) * (s_[1] - s_[0])]), d

    bs_, hs = run_on(NF, Lb, stand_in)
    w_ = w0 + (stand - w0) * ease_in(np.linspace(0, 1, 200))
    st_ = bs_ + w_[:, None] * np.c_[-hs[:, 1], hs[:, 0]]
    Lt = length(st_)
    ft_, hf_ = run_on(C0, Lt, -lean)
    top_c = ft_[-1] + fall * np.array((-hf_[-1, 1], hf_[-1, 0]))
    Ct = N_ + collar_end * fold_v(unit(notch_open - gorge))
    front_roll = bez(X, C0)
    aG = float(np.linalg.norm(X - Gc))
    aN = aG + float(np.linalg.norm(NF - Gc))
    Lf = length(front_roll)
    outer = bez(top_c, top_c - 0.055 * hf_[-1], Ct + 0.040 * fold_v(unit(notch_open - gorge + 70)), Ct)
    n_top = n_of(join(front_roll, st_))
    ne, no = max(2, round(collar_end / h)), n_of(outer)

    def frame(foot, d):
        R = np.array(((-d[0], -d[1]), (d[1], -d[0])))
        return (lambda c: (c - foot) @ R.T), (lambda c: c @ R + foot)

    to_s, back_s = frame(bs_[-1], hs[-1])
    to_f, back_f = frame(ft_[-1], hf_[-1])
    both = lambda half: [(k + "_r", c, n) for k, c, n in half] + [(k + "_l", mirror(c), n) for k, c, n in half[::-1]]
    top_s, top_f = to_s(join(front_roll, st_)), to_f(join(front_roll, ft_))
    Stand = Cut(
        "Collar_stand",
        both(
            [
                ("neck_in", to_s(bez(X, Gc)), nk["neck_in"]),
                ("neck_f", to_s(bez(Gc, NF)), nk["neck_f"]),
                ("back", to_s(bs_), nkb),
            ]
        )
        + [("top_l", mirror(top_s)[::-1], n_top), ("top_r", top_s[::-1], n_top)],
        h,
    )
    Fall = Cut(
        "Collar_fall",
        [
            ("gorge_r", to_f(bez(N_, X)), nk["gorge"]),
            ("top_r", top_f, n_top),
            ("top_l", mirror(top_f), n_top),
            ("gorge_l", mirror(to_f(bez(N_, X))), nk["gorge"]),
            ("end_l", mirror(to_f(bez(Ct, N_))), ne),
            ("outer", join(mirror(to_f(outer)), to_f(outer)), 2 * no),
            ("end_r", to_f(bez(Ct, N_)), ne),
        ],
        h,
    )

    def drape_collar():
        from mathutils.bvhtree import BVHTree

        F, B = fronts["r"].sheet, backs["r"].sheet
        nb_dense = resample(neck_b, 600)
        half = lambda c: np.where(c.uv[:, 0] < 0, -1.0, 1.0)
        flip_ = np.array((-1.0, 1, 1))
        # Along the neck seam: where it runs, how the stand rises from it, and how the jacket falls away below it.
        ag = np.linspace(0, aN + Lb, 160)
        nf_ = ag <= aN
        Q, wall, down = (np.empty((160, 3)) for _ in range(3))
        pt = at(join(bez(X, Gc), bez(Gc, NF), bs_), ag)
        Q[nf_] = F(pt[nf_])
        down[nf_] = -norm(F.jac @ rn)
        t = np.clip((ag - aN) / Lb, 0, 1)
        jb = np.minimum((t * 600).astype(int), 600)[~nf_]
        tb_ = norm(np.gradient(nb_dense, axis=0)[jb])
        nb_ = np.c_[-tb_[:, 1], tb_[:, 0]]
        nb_ *= np.where(nb_[:, 1:] > 0, -1, 1)
        Q[~nf_] = B(nb_dense[jb])
        down[~nf_] = norm(np.einsum("nij,nj->ni", B.jac, nb_))
        r = norm(Q * (1, 1, 0) - (0, 0.015, 0))
        wall = norm(np.array((0, 0, 1.0)) - (lean_side + (lean_back - lean_side) * t)[:, None] * r)
        z = ease_in((ag - aG) / (aN - aG))[:, None]
        wall = norm(z * wall - (1 - z) * down)
        ker = np.exp(-0.5 * ((ag[:, None] - ag) / 0.016) ** 2) * (ag[None] > aG - 0.02)
        mir = np.exp(-0.5 * ((2 * ag[-1] - ag[:, None] - ag) / 0.016) ** 2)
        tot = (ker + mir).sum(1)[:, None]
        late = ag > aG + 0.01
        soft = lambda f: np.where(late[:, None], (ker @ f + mir @ (f * flip_)) / tot, f)
        Q, wall, down = soft(Q), norm(soft(wall)), norm(soft(down))
        tan = norm(np.gradient(Q, axis=0))
        out = np.cross(wall, tan)
        out *= np.sign((out * (r + (0, 0, 0.3))).sum(1))[:, None]
        nor = np.cross(down, tan)
        nor *= np.sign((nor * (r * 0.3 + (0, 0, 1))).sum(1))[:, None]
        mid_ = norm(out + nor)
        Q = Q + (0.0085 + 0.5 * sag) * wall
        wg = np.interp(ag, np.linspace(aN, aN + Lb, 200), w_)

        def pose(a, e, lf):
            on = lambda f: np.stack([np.interp(a, ag, f[:, k]) for k in range(3)], 1)
            z = np.clip(abs(e) / 0.015, 0, 1)[:, None]
            e_ = e[:, None]
            off = norm(np.where(e_ >= 0, on(mid_) * (1 - z) + on(out) * z, on(mid_) * (1 - z) + on(nor) * z))
            return on(Q) + np.where(e_ >= 0, e_ * on(wall), -e_ * on(down)) + lf[:, None] * off, off

        def relax(cut, x, off, lo, hi, inner, rise=None, bed=None, over=None):
            side = half(cut)[:, None] * (1, 0, 0) + (0, 1, 1)
            home, off = x * side, off * side
            home[abs(cut.uv[:, 0]) < 1e-6, 0] = 0
            x = home.copy()
            settled = round(700 * max(1, 0.015 / h) ** 2.5)
            e = edges_of(cut.tri)
            L0 = np.linalg.norm(cut.uv[e[:, 0]] - cut.uv[e[:, 1]], axis=1)
            cnt = np.bincount(e.ravel())
            for it in range(settled + 400):
                slack = 0.15 if it >= settled else 1
                d = x[e[:, 1]] - x[e[:, 0]]
                l = np.linalg.norm(d, axis=1)
                c = ((l - L0) * np.where(l > L0, 1, slack) / l / 2)[:, None] * d
                g = np.zeros_like(x)
                np.add.at(g, e[:, 0], c)
                np.add.at(g, e[:, 1], -c)
                x = x + 1.8 * g / cnt[:, None]
                x += 0.01 * (home - x) * (it < 500)
                d = ((x - home) * off).sum(1)
                x += (np.clip(d, lo, hi) - d)[:, None] * off  # it slides on its own side of the other cloth
                if rise is not None:
                    d = ((x - home) * (rise * side)).sum(1)
                    x += (np.maximum(d, -0.003) - d)[:, None] * (rise * side)
                if bed is not None and it % 10 == 9:
                    for k in over:
                        loc, n, *_ = bed.find_nearest(tuple(x[k]))
                        n = np.array(n) * (1 if np.array(n) @ off[k] > 0 else -1)
                        g_ = float((x[k] - np.array(loc)) @ n)
                        if g_ < 0.004 + 1.6 * sag and abs(n @ off[k]) > 0.3:
                            x[k] += (0.004 + 1.6 * sag - g_) * n
                if inner and it % 10 == 9:
                    for k in range(len(x)):
                        s_, n = body.nearest(x[k])
                        g_ = float((x[k] - s_) @ n)
                        if g_ < 0.0035 + sag:
                            x[k] += (0.0035 + sag - g_) * n
            cut.place(x, flip=False)

        # the stand
        p = back_s(Stand.uv * (half(Stand)[:, None] * (1, 0) + (0, 1)))
        dense = resample(join(bez(X, Gc), bez(Gc, NF), bs_), 1500)
        i, _, e = on_line(p, dense)
        a = i * (aN + Lb) / 1500
        x, off = pose(a, np.maximum(e, 0), 0 * e)
        near = a < aG + 0.02
        w = ease_in((a[near] - aG) / 0.02)[:, None]
        x[near] = x[near] * w + F(p[near] + 0.005 * rn) * (1 - w)
        off[near] = norm(off[near] * w + F.nor * (1 - w))
        relax(Stand, x, off, -0.009, 0.0005, True, norm(np.stack([np.interp(a, ag, wall[:, k]) for k in range(3)], 1)))
        # the fall
        p = back_f(Fall.uv * (half(Fall)[:, None] * (1, 0) + (0, 1)))
        dense = resample(join(front_roll, ft_), 1500)
        i, _, f = on_line(p, dense)
        b = i * (Lf + Lt) / 1500
        f = np.maximum(f, 0)
        lf = np.minimum(0.007 + 0.3 * f, 0.012) + sag
        q = np.array([fold(k) for k in p])
        dn = resample(join(bez(X, Gc), bez(Gc, NF)), 400)
        i, _, e = on_line(q, dn)
        a = np.where(b <= Lf, i * aN / 400, aN + Lb * (b - Lf) / Lt)
        e = np.where(b <= Lf, e, np.interp(a, ag, wg) - f)
        x, off = pose(a, e, lf)
        near = a < aG + 0.02
        w = ease_in((a[near] - aG) / 0.02)[:, None]
        g = F(q[near], lf[near])
        x[near] = x[near] * w + g * (1 - w)
        off[near] = norm(off[near] * w + F.nor * (1 - w))
        vs, fs_ = [], []
        for c in (*fronts.values(), *backs.values()):
            fs_ += [tuple(int(q_) + len(vs) for q_ in t_) for t_ in (c.sheet.tri if c.name[0] == "F" else c.tri)]
            vs += [tuple(q_) for q_ in c.xyz]
        relax(Fall, x, off, -0.001, 0.02, False, None, BVHTree.FromPolygons(vs, fs_), np.where(e < -0.012)[0])

    drape_collar()
    # ----- the pockets: a flap over front and side panel, a welt on the wearer's left breast
    extra, flaps = [Stand, Fall], {}
    fw, fh = wf + ws, 0.052
    for t, m in (("r", 1), ("l", -1)):
        fe = [
            (
                "foot",
                join(
                    bez((0, -fh + 0.020), (0, -fh + 0.006), (0.006, -fh), (0.020, -fh)),
                    bez((0.020, -fh), (fw - 0.020, -fh)),
                    bez((fw - 0.020, -fh), (fw - 0.006, -fh), (fw, -fh + 0.006), (fw, -fh + 0.020)),
                ),
            ),
            ("end_b", bez((fw, -fh + 0.020), (fw, 0))),
            ("top_s", bez((fw, 0), (wf, 0)), pb),
            ("top_f", bez((wf, 0), (0, 0)), pa),
            ("end_f", bez((0, 0), (0, -fh + 0.020))),
        ]
        c = Cut("Flap_" + t, fe if m > 0 else flipped(fe), h)
        u = c.uv[:, 0] * m
        v = c.uv[:, 1]
        lf = 0.0035 + 0.003 * np.clip(-v / 0.02, 0, 1) + sag
        a = fronts[t].sheet(np.c_[pf0[0] + u, pf0[1] + v], lf)
        b = sides[t].sheet(np.c_[ps1[0] + u - wf, ps1[1] + v], lf)
        z = ease_in((u - wf + 0.012) / 0.024)[:, None]
        x = a * (1 - z) + b * z
        x = settle(c, x, v, 0)
        flaps[t] = c.place(x * (m, 1, 1), flip=False)
        extra.append(c)
    wd = (wb - wa) / np.linalg.norm(wb - wa)
    wm = np.stack([wd, wn / np.linalg.norm(wn)])
    loc_ = lambda c: (c - wa) @ wm.T
    welt = Cut(
        "Welt",
        [
            ("foot", loc_(bez(wa, wb)), nw[0]),
            ("end_b", loc_(bez(wb, wb + wn)), nw[1]),
            ("top", loc_(bez(wb + wn, wa + wn))),
            ("end_f", loc_(bez(wa + wn, wa)), nw[1]),
        ],
        h,
    )
    S_ = fronts["r"].sheet
    welt.place(
        lay_on(
            welt.uv,
            welt.tri,
            S_(welt.uv @ wm + wa, 0.006 + sag),
            np.ones(len(welt.uv), bool),
            S_.xyz,
            S_.tri,
            S_.out,
            np.full(len(welt.uv), 0.005 + sag),
            200,
        ),
        flip=False,
    )
    extra.append(welt)
    # ----- the sleeves, on tubes round the arms
    ax = (E - S) / La
    fo = (W - E) / np.linalg.norm(W - E)
    TT = np.linspace(-0.2, 0.9, 2201)
    w = np.clip((TT - La + elbow / 2) / elbow, 0, 1)[:, None]
    dirs = (1 - w) * ax + w * fo
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    line = np.cumsum(dirs, 0) * (TT[1] - TT[0])
    line += S - line[np.argmin(abs(TT))]
    # The tube runs down the middle of the shirt sleeve, not down the bones.
    v = np.array([p.co[:] for p in shirt.data.vertices])
    v = v[v[:, 0] > S[0]]
    tt = np.arange(0.10, La + float(np.linalg.norm(W - E)) - 0.01, 0.02)
    mids = []
    for t in tt:
        k = int(np.argmin(abs(TT - t)))
        d = dirs[k]
        r = v - line[k]
        r = r[(abs(r @ d) < 0.014) & (np.linalg.norm(r, axis=1) < 0.10)]
        r = r - (r @ d)[:, None] * d
        o = np.array(((d[2], 0, -d[0]), (0, 1, 0)))
        q = r @ o.T
        mids.append((q.min(0) + q.max(0)) / 2 @ o)
    for _ in range(4):
        mids = np.vstack(
            [mids[:1], (np.array(mids[:-2]) + 2 * np.array(mids[1:-1]) + np.array(mids[2:])) / 4, mids[-1:]]
        )
    line = line + np.stack([np.interp(TT, tt, np.array(mids)[:, k]) for k in range(3)], 1)
    R = (bw + 0.028) / 2 / math.pi
    drop = (rings[-1, :, 0].max() + drop_more + R * abs(ax[2]) - S[0]) / ax[0]
    ve = drop - La

    def bow(v):
        d = np.maximum(ve + 0.11 - v, 0)
        return math.tan(math.radians(flex)) * np.where(d < 0.22, d * d / 0.44, d - 0.11)  # the forearm comes forward

    n_s = n_of(np.array(((0, foot), (0, f_hi[0, 1]))), h=h_f)

    def seam(x0, x1, top_v, s):
        v = vv(foot, top_v)
        return np.c_[np.interp(v, (foot, 0), (x0, x1)) + s * bow(v), v]

    gf, gb, gc = wf_ - qb, wb_ - qb, cw / 2 - qc
    fy, by = f_lo[-1, 1], b_lo[-1, 1]
    bf = float(bow(foot))
    up_e = [
        ("cuff", bez((-qc - bf, foot), (qc - bf, foot))),
        ("seam_b", seam(qc, qb, by, -1), n_s),
        ("cap_b", b_hi, A["hi_b"]),
        ("cap_f", f_hi[::-1], A["hi_f"]),
        ("seam_f", seam(-qc, -qb, fy, -1)[::-1], n_s),
    ]
    a1, a2 = (s_fs - s_f) * KU, (s_bs - s_f) * KU
    lo_e = [
        ("cuff", bez((-gc + bf, foot), (gc + bf, foot))),
        ("seam_f", seam(gc, gf, fy, 1), n_s),
        ("cap_f", seg(under, 0, a1), A["lo_f"]),
        ("cap_m", seg(under, a1, a2), A["mid"]),
        ("cap_b", split(under, a2)[1], A["lo_b"]),
        ("seam_b", seam(-gc, -gb, by, 1)[::-1], n_s),
    ]

    def tube(cut, m, turn_a, s):
        u, v = cut.uv.T
        t = drop - v
        u = u - s * bow(v)
        c, d = (np.stack([np.interp(t, TT, a[:, k]) for k in range(3)], 1) for a in (line, dirs))
        r = (np.interp(v, (foot, 0), (cw + 0.030, bw + 0.028))) / 2 / math.pi
        a = u / r + turn_a
        fw = np.array((0.0, 1.0, 0.0)) - d[:, 1:2] * d
        fw /= np.linalg.norm(fw, axis=1)[:, None]
        o = np.cross(fw, d)
        o *= np.sign(o[:, :1])
        return cut.place(
            settle(cut, c + r[:, None] * (np.cos(a)[:, None] * o + np.sin(a)[:, None] * fw), v, 0) * (m, 1, 1),
            flip=m < 0,
        )

    slv = {
        t: (tube(Cut("Upper_" + t, up_e, h_f), m, 0.0, -1), tube(Cut("Under_" + t, lo_e, h_f), m, math.pi, 1))
        for t, m in (("r", 1), ("l", -1))
    }
    pieces = [*fronts.values(), *sides.values(), *backs.values(), *slv["r"], *slv["l"], *extra]
    for c in pieces:
        suiting(c.obj, NAVY)
        c.press(getattr(c, "flat", None))
    wool = solver.create_group("Wool", "SHELL")
    p = wool.param
    p.use_group_bounding_box_diagonal = False
    p.contact_gap = 0.002
    p.shell_density = FABRIC["density"]
    p.shell_young_modulus = FABRIC["young"]
    p.shell_poisson_ratio = FABRIC["poisson"]
    p.bend = FABRIC["bend"]
    p.friction = FABRIC["friction"]
    p.bend_rest_angle_source = "FROM_REFERENCE"
    p.enable_strain_limit = True
    p.strain_limit_percent = strain
    for c in pieces:
        wool.add(c.obj.name)
        solver.set_rest_shape_source(
            group_uuid=wool.uuid,
            object_name=c.obj.name,
            source="UV_PATTERN",
            pattern_uv_map="Pattern",
            pattern_scale=1.0,
        )
        solver.set_bend_reference_shape_key(group_uuid=wool.uuid, object_name=c.obj.name, shape_key_name="Pressed")
        # The interfacing: canvas through the chest, along the front edge and over the shoulders, a tape in every hem.
        u, v = abs(c.uv[:, 0]), c.uv[:, 1]
        g = c.obj.vertex_groups.new(name="Interfacing")
        k = np.zeros(len(u))
        if c.name[0] == "F":
            k = np.maximum(
                1 - ease_in((c.uv[:, 0] * (1 if c.name[-1] == "r" else -1) - edge_canvas) / 0.05),
                ease_in((v - chest_canvas) / 0.10),
            )
        if c.name[0] == "B":
            k = ease_in((v - stay) / 0.04)
        k = np.maximum(k, 0.7 * (1 - ease_in((v - (foot if c.name[0] == "U" else v0) - 0.025) / 0.02)))
        if c.name[0] == "U":  # the sleeve head: a strip of wadding holds the cap round
            k = np.maximum(k, head * ease_in((v - H + head_low) / 0.03))
        if c in extra:
            k = np.full(len(u), 1.0 if c in (Stand, Fall) else 0.5)
        for i, w in enumerate(k):
            g.add([i], float(w), "REPLACE")
    solver.add_material_map(
        group_uuid=wool.uuid,
        parameter="bend",
        source_type="VERTEX_GROUP",
        source_name="Interfacing",
        target_value=FABRIC["canvas"],
    )
    solver.param.frame_count = frame_count
    solver.param.gravity = (0, 0, -0.5)
    # The weight comes on early: without it a pocket flap can swing up while the seams close.
    solver.param.dyn("gravity").time(12).hold().time(30).change((0, 0, -9.8))

    def flap_side(f, d):
        """The flap over the side panel, without the point it already shares with the front."""
        a, b = list(f.runs["top_s"]), list(d.runs["pocket"])
        a = a if abs(f.uv[a[0], 0]) < abs(f.uv[a[-1], 0]) else a[::-1]
        b = b if abs(d.uv[b[0], 0]) < abs(d.uv[b[-1], 0]) else b[::-1]
        return a[1:], b[1:]

    on_face = (*flaps.values(), welt)  # a flap or a welt is sewn on the face of the cloth and stays a layer of its own

    def sew(a, ra, b, rb, name, ia=None, ib=None):
        solver.sew_seam(
            a.obj.name,
            ", ".join(map(str, ia or a.runs[ra])),
            b.obj.name,
            ", ".join(map(str, ib or b.runs[rb])),
            name=name,
        )

    sew(backs["r"], "cb", backs["l"], "cb", "Centre back")
    for t in "rl":
        F, D, B = fronts[t], sides[t], backs[t]
        up_, lw = slv[t]
        sew(F, "dart_a", F, "dart_b", "Dart " + t)
        sew(F, "side", D, "front", "Front side " + t)
        sew(D, "back", B, "side", "Back side " + t)
        sew(F, "shoulder", B, "shoulder", "Shoulder " + t)
        sew(up_, "cap_f", F, "arm_hi", "Cap front " + t)
        sew(up_, "cap_b", B, "arm_hi", "Cap back " + t)
        sew(lw, "cap_f", F, "arm_lo", "Under front " + t)
        sew(lw, "cap_m", D, "arm", "Under side " + t)
        sew(lw, "cap_b", B, "arm_lo", "Under back " + t)
        sew(up_, "seam_f", lw, "seam_f", "Sleeve front " + t)
        sew(up_, "seam_b", lw, "seam_b", "Sleeve back " + t)
        w = "_" + t
        sew(Fall, "gorge" + w, F, "gorge", "Gorge " + t)
        sew(Stand, "top" + w, Fall, "top" + w, "Collar fold " + t)
        for k in ("neck_in", "neck_f"):
            sew(Stand, k + w, F, k, "Collar %s %s" % (k, t))
        sew(Stand, "back" + w, B, "neck", "Collar back " + t)
        sew(flaps[t], "top_f", F, "pocket", "Flap front " + t)
        sew(flaps[t], None, D, None, "Flap side " + t, *flap_side(flaps[t], D))
    sew(
        welt,
        None,
        fronts["r"],
        None,
        "Welt",
        [*welt.runs["end_f"], *welt.runs["foot"][1:], *welt.runs["end_b"][1:]],
        fronts["r"].runs["welt"],
    )
    faced = {c.obj.name for c in on_face}
    for a, b in solver.get_merge_pairs():
        solver.set_merge_pair_properties(object_a=a, object_b=b, stitch_stiffness=stitch, weld=not faced & {a, b})
    # The button that is done up: a few threads between the fronts at the waist.
    R_, L_ = fronts["r"], fronts["l"]
    spot = np.array((0, brk - 0.012))
    near = lambda c: int(np.argmin(np.linalg.norm(c.uv - spot, axis=1)))

    def threads(c):
        i = near(c)
        e = edges_of(c.tri)
        q = [j for j in set(e[(e == i).any(1)].ravel()) - {i}]
        q = sorted(q, key=lambda j: -c.uv[j, 1])
        return [q[0], i, q[-1]]

    ia = threads(R_)
    # Each thread goes straight through. A run follows edges, so the outer two are
    # taken among the neighbors of the middle one.
    mid = int(np.argmin(np.linalg.norm(L_.uv - R_.uv[ia[1]], axis=1)))
    e = edges_of(L_.tri)
    beside = sorted(set(e[(e == mid).any(1)].ravel().tolist()) - {mid})
    top = min(beside, key=lambda j: np.linalg.norm(L_.uv[j] - R_.uv[ia[0]]))
    low = min((j for j in beside if j != top), key=lambda j: np.linalg.norm(L_.uv[j] - R_.uv[ia[2]]))
    ib = [int(top), mid, int(low)]
    sew(R_, None, L_, None, "Button", ia, ib)
    # The trimmings: two buttons and their holes on the lapping front, three small buttons at each cuff.
    for k in range(2):
        y = brk - 0.012 - 0.105 * k
        fasten(button("Button %d" % (k + 1), 0.0105), R_, np.array((0, y)), 1, 0.0024)
        fasten(buttonhole("Buttonhole %d" % (k + 1), 0.020), R_, np.array((-0.0045, y)), 1, 0.0012)
    for t, m in (("r", 1), ("l", -1)):
        for k in range(3):
            v = foot + 0.034 + 0.017 * k
            fasten(
                button("Cuff button %s%d" % (t, k + 1), 0.0072),
                slv[t][0],
                np.array((float(np.interp(v, (foot, 0), (qc, qb)) - bow(v)) - 0.015, v)),
                1 if m > 0 else -1,
                0.0022,
            )
    solver.set_scene_parameters(post_snap_exactly=False)  # the pieces as solved
    view = bpy.data.objects[solver.add_finished_view(thickness=0.0022)["object"]]
    view["ppf_example"] = EXAMPLE
    for mod in view.modifiers:
        if mod.type == "NODES":
            mod.node_group["ppf_example"] = EXAMPLE
    body.pose(begin=begin, frames=motion)  # sewn and settled first; then the arms come down
    solver.recapture_all_deformations(wait=True)  # the moving figure, ready to transfer
    return pieces


if __name__ == "__main__":
    build()
