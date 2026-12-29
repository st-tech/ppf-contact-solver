# File: tailor-trousers.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Launch inside Blender (Scripting workspace, or
# `blender --python examples/blender/tailor-trousers.py`) to tailor a pair of trousers.
#
# Wool trousers cut from a flat block that is drafted from the figure's own waist, hip, rise and inseam. Each leg
# has a front, a back and the hip piece behind the slant pocket; a waistband in two halves goes on top. The flat
# cut is the rest shape of the cloth, so nothing but the cut and gravity gives the garment its form. The creases
# are pressed in: along them the cloth rests folded.
#
# Transfer and Run as usual. The seams are listed under Tailor in the panel. The pieces that are simulated lie inside
# the finished garment, which follows them: a click on it selects a piece.

import math

import bpy
import numpy as np

EXAMPLE = "tailor-trousers"
WOOL = dict(density=1.0, young=2000.0, bend=9.0, crease=100.0, friction=0.08, strain=20.0)
INTERFACED = dict(density=1.0, young=8000.0, bend=90.0, friction=0.6, strain=8.0)
BLOCK = dict(fork=0.175, seat_angle=13.0, knee=0.250, hem=0.234)
COLOUR = (0.105, 0.110, 0.122)
LIMITS = {"n": (18, 64)}


def check(n: int, hip_ease: float, **_):
    """Refuse, before anything is cleared, an ease that is no trousers'."""
    if not 0.02 <= hip_ease <= 0.20:
        raise ValueError(f"hip_ease must be between 0.02 and 0.20 m, got {hip_ease!r}")


def _addon_module(path):
    import addon_utils
    import importlib
    root = next(m.__name__ for m in addon_utils.modules() if m.__name__.endswith(".ppf_contact_solver"))
    return importlib.import_module(f"{root}.{path}")


class _Dressed:
    """The nearest point of the figure or of what it wears."""

    def __init__(self, body, worn):
        from mathutils.bvhtree import BVHTree
        verts, tris = [tuple(v) for v in body.verts], [tuple(map(int, t)) for t in body.tris]
        for obj in worn:
            obj.data.calc_loop_triangles()
            tris += [tuple(i + len(verts) for i in t.vertices) for t in obj.data.loop_triangles]
            verts += [tuple(v.co) for v in obj.data.vertices]
        self.tree = BVHTree.FromPolygons(verts, tris)
        # The way out is the line from the nearest spot to the point. On an edge either of two triangles may be found, so
        # what is taken from them, the side and the way out of the skin itself, is blended from the corners: with the
        # triangle's own normal the garment would start a little differently each time.
        self.verts, self.tris = np.array(verts, float), np.array(tris, int)
        a, b, c = (self.verts[self.tris[:, k]] for k in range(3))
        face = np.cross(b - a, c - a)
        _, same = np.unique(np.round(self.verts, 6), axis=0, return_inverse=True)
        same = same.ravel()
        out = np.zeros((same.max() + 1, 3))
        for k in range(3):
            np.add.at(out, same[self.tris[:, k]], face)
        self.out = (out / np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None])[same]

    def nearest(self, p):
        q, own, k, _ = self.tree.find_nearest(p)
        tri = self.tris[k]
        a, b, c = self.verts[tri]
        u, v, w = b - a, c - a, np.array(q) - a
        uu, uv, vv, wu, wv = u @ u, u @ v, v @ v, w @ u, w @ v
        det = max(uu * vv - uv * uv, 1e-18)
        s, t = np.clip((vv * wu - uv * wv) / det, 0, 1), np.clip((uu * wv - uv * wu) / det, 0, 1)
        n = (1 - s - t) * self.out[tri[0]] + s * self.out[tri[1]] + t * self.out[tri[2]]
        size = np.linalg.norm(n)
        n = n / size if size > 0.2 else np.array(own)
        way = np.array(p) - np.array(q)
        far = np.linalg.norm(way)
        return np.array(q), way / far * (1.0 if way @ n > 0 else -1.0) if far > 2e-4 else n


def _pressed(name, v, top):
    """How sharp the crease is along the leg: full below the seat, gone towards the waist."""
    end = -9.0 if name.startswith("Hip") else top - 0.05 if name.startswith("Front") else 0.10
    return 1.0 - _smooth((v - end + 0.10) / 0.10)


def _press(cut, sign, top, angle=75.0):
    """The flat piece folded along its crease as the iron leaves it, in the pose the leg wears it."""
    u, v = cut.uv.T
    a = np.radians(angle / 2) * _pressed(cut.name, v, top)
    return np.c_[u * np.cos(a), sign * np.abs(u) * np.sin(a), v]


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
    mesh.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces])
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
    ni = inside[tris].sum(axis=1)
    out_v, out_d, cache = [verts], [vdata], {}
    new_v, new_d = [], []
    base = len(verts)

    def cut(a, b):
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
        two.append((b, c, ac))
        two.append((b, ac, ab))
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
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        shader = [nd for nd in mat.node_tree.nodes if nd.type == "BSDF_PRINCIPLED"][0]
        shader.inputs["Base Color"].default_value = (0.92, 0.91, 0.88, 1.0) if tone == "white" else (0.62, 0.62, 0.63, 1.0)
        shader.inputs["Roughness"].default_value = 0.92
        mesh.materials.append(mat)
        if lower:
            self.underlayer_top_z, self.underlayer_lower_obj = float(top_z), obj
        else:
            self.underlayer_bottom_z, self.underlayer_obj = float(bottom), obj
        return obj

    def _garment(self, verts, faces, rgb, name, rough=0.92, rim=0.0025, even=8, collection=None):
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

    def tee(self, bottom=None, sleeve=0.150, lift=0.006, hem=0.0, rgb=(0.72, 0.73, 0.73), name="Tee", collection=None, sleeve_lift=0.008, rim=0.0025, hang=None):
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

    def flats(self, rgb=(0.030, 0.026, 0.026), name="Flats", collection=None):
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
        obj = self._garment(both, np.concatenate([t, t[:, ::-1] + len(v)]), rgb, name, rough=0.38, rim=0.0, even=0, collection=collection)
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
            mat = bpy.data.materials.new(f"{name} {key}")
            mat.use_nodes = True
            shader = [nd for nd in mat.node_tree.nodes if nd.type == "BSDF_PRINCIPLED"][0]
            shader.inputs["Base Color"].default_value = (*rgb, 1.0)
            shader.inputs["Roughness"].default_value = rough
            mesh.materials.append(mat)
        mesh.polygons.foreach_set("material_index", slot)
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        (collection or bpy.context.scene.collection).objects.link(obj)
        self.worn.append(obj)
        obj["ppf_static"] = True
        return obj

    def shoes(self, rgb=(0.020, 0.013, 0.010), name="Shoes", collection=None):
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
        self.shoes_obj = self._pieces(name, pair, {"leather": (rgb, 0.30), "sole": (tuple(0.5 * c for c in rgb), 0.55), "lace": (tuple(0.6 * c for c in rgb), 0.75), "sock": ((0.016, 0.017, 0.020), 0.9)}, collection)
        return self.shoes_obj

    def shirt(self, bottom=None, lift=0.0028, cuff=0.028, rgb=(0.84, 0.84, 0.82), name="Shirt", collection=None):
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
        obj = self._pieces(name, parts, {"cloth": (rgb, 0.85), "button": ((0.80, 0.79, 0.75), 0.25), "thread": ((0.45, 0.44, 0.42), 0.8)}, collection)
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
        bmesh.ops.dissolve_degenerate(bm, dist=0.0001, edges=bm.edges[:])                             # true slivers go everywhere
        wall = {v for v in wall if v.is_valid}
        bmesh.ops.dissolve_degenerate(bm, dist=0.0008, edges=[e for e in bm.edges if not wall.intersection(e.verts)])
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")      # nor the points they leave behind
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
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
        """{point: its height over the surface *tree*} for those of *points* within *reach* of it or below it."""
        out = {}
        for j, p in enumerate(points):
            q, n, _, d = tree.find_nearest(Vector(p), 0.02)
            if q is not None:
                deep = (Vector(p) - q).dot(n)
                if d < reach or deep < 0.0:
                    out[j] = (deep, np.array(q), np.array(n)) if whole else deep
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

    def _pose_map(self, p, share, arms, stance, more=None, sway=0.0):
        """Where the points *p* (n, 3) of the figure as built go: *share* (0 to 1) of the way into the pose of ``pose``;
        *more*: what a ``_POSES`` entry adds; *sway*: the degrees the chest has turned about the spine at mid-motion."""
        more = more or {}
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
        q = trunk.copy()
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
        return q

    def pose(self, begin=30, frames=40, arms=None, stance=None, keys=12, trimmings=(), kind="relaxed", turn=0.0):
        """Let the figure, and everything it wears, move from the A-pose into a relaxed stand: still until frame
        *begin*, then *frames* frames of motion, then still. *arms*: for the right and the left one, the degrees the
        upper arm comes down, goes back, and the elbow bends. *stance*: the tilt of the hips in degrees, the weight on the
        figure's side of +x (negative: the other leg; 0: the legs and the trunk stay). The motion is a shape key sequence: the solver takes it
        after Capture Deformation (``solver.recapture_all_deformations(wait=True)``). Call it last, when all is put on.
        *trimmings*: other objects that lie on the figure and are only seen, such as a button on a pinned band; what
        is pinned to the figure takes its motion from ``carried``. *kind*: "relaxed", or "stand": the weight on one leg, the
        free one bent and a little ahead, the feet turned out, the arms closer and the head turned. It sets *arms* and
        *stance* where they are None. *turn*: the degrees the chest turns about the spine and back during the motion, shoulders,
        arms and head with it, so that the cloth of the front is moved too; the end of the motion is the same."""
        more = dict(_POSES[kind])
        more.update(more.pop(self.kind, {}))
        arms, stance = more.pop("arms") if arms is None else arms, more.pop("stance") if stance is None else stance
        more = {key: value for key, value in more.items() if key not in ("arms", "stance")}
        times = np.linspace(0.0, 1.0, keys + 1)
        shares = times ** 3 * (times * (6.0 * times - 15.0) + 10.0)
        flesh = [BVHTree.FromPolygons(self._pose_map(self.verts, e, arms, stance, more, turn).tolist(),
                                      self.tris.tolist()) for e in shares]
        for obj in (self.obj, *self._worn(), *trimmings):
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
                        for j, (deep, q, n) in self._off(flesh[i], moved, 0.004, True).items():
                            if deep < near.get(j, 0.004):
                                moved[j] = q + n * near.get(j, 0.004)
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


def body_material(obj, tone="clay", name="Body"):
    """Matte clay (``tone="clay"``) or a skin tone (``"skin"``) with a little subsurface scattering."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    color = (0.74, 0.70, 0.64, 1.0) if tone == "clay" else (0.80, 0.55, 0.42, 1.0)
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = 0.62 if tone == "clay" else 0.5
    for key, value in (("Subsurface Weight", 0.08), ("Subsurface Scale", 0.01), ("Specular IOR Level", 0.25)):
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = value
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.45, 0.30) if tone == "skin" else (0.6, 0.55, 0.5)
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


def build_body(kind="female", height=None, res=0.005, max_tris=40000, tone="clay", name="Body", collection=None,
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
    mesh = _make_mesh(name, verts, tris)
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
    body.spec = dict(BODY_SPECS[kind], height=base)
    if tone:
        body_material(obj, tone)
    if timing is not None:
        timing["build_s"] = _time.time() - t0
    return body
# --- body:end ---

# --- studio:begin (generated from studio.py by splice.py; edit it there) ---

STUDIO = ("Studio", "Studio Floor", "Studio Key", "Studio Fill", "Studio Rim", "Studio Backdrop", "Studio Edge", "Studio Hero",
          "Studio Camera", "Studio Upper", "Studio Lower", "Studio Close-up")


def studio(height=1.80, detail=None, detail_from=-20.0, turn=-24.0, half=(0.74, 0.295), final=False):
    """A photographer's studio round a figure of *height* that stands at the origin and looks to -y.

    The backdrop is grey paper all the way round, which begins to rise close behind the figure: no view shows an edge or
    a horizon. Lights, paper and cameras hang on the empty ``Studio``: turn it about z to see another side (0 the front,
    90 the figure's left, 180 the back), and the light comes along. The key stands high to one side and rakes over the
    cloth, so folds show; the fill is large and weak; two rims from behind draw the outline, also of dark cloth.
    The cameras: ``Studio Hero`` the whole figure in three-quarter view, the one the scene starts with; ``Studio Camera``
    whole figure, straight on to the rig; ``Studio Upper`` and ``Studio Lower`` half figure round the shares *half* of
    the height; ``Studio Close-up`` 0.4 m of cloth round the point *detail*, from *detail_from*
    degrees, with a little depth of field. *final*: the settings of a finished picture; without it, of a quick one."""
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
    view.look = "AgX - Medium High Contrast"
    view.exposure = 0.0
    world = scene.world or bpy.data.worlds.new("Studio World")
    scene.world, world.use_nodes = world, True
    shader = world.node_tree.nodes.get("Background")
    if shader is not None:
        shader.inputs["Color"].default_value, shader.inputs["Strength"].default_value = (0.86, 0.90, 0.95, 1.0), 0.17

    # The backdrop: a floor that sweeps up into a wall, soon behind the figure and late behind the camera.
    sweep, wall, sides, steps = 5.0, 8.0, 96, 24
    verts, faces = [], []
    for i in range(steps + 3):
        t = min(max(i - 1, 0), steps) * math.pi / (2 * steps)
        for k in range(sides):
            a = 2 * math.pi * k / sides
            flat = 4.2 - 2.8 * math.sin(a)                      # +y lies behind the figure
            r = 0.4 if i == 0 else flat + sweep * math.sin(t)
            verts.append((r * math.cos(a), r * math.sin(a), (wall if i == steps + 2 else sweep - sweep * math.cos(t)) - 0.001))
    for i in range(steps + 2):
        faces += [(i * sides + k, i * sides + (k + 1) % sides, (i + 1) * sides + (k + 1) % sides, (i + 1) * sides + k) for k in range(sides)]
    mesh = bpy.data.meshes.new("Studio Floor")
    mesh.from_pydata(verts, [], [tuple(range(sides))] + [tuple(reversed(f)) for f in faces])
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    paper = bpy.data.materials.get("Studio Paper") or bpy.data.materials.new("Studio Paper")
    paper.use_nodes = True
    shader = next(n for n in paper.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value, shader.inputs["Roughness"].default_value = (0.15, 0.15, 0.15, 1.0), 1.0
    shader.inputs["Specular IOR Level"].default_value = 0.0
    mesh.materials.append(paper)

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

    chest = (0.0, 0.0, 0.62 * height)
    for name, azimuth, elevation, distance, energy, wide, high, color in (
            ("Studio Key", -62.0, 42.0, 3.4, 440.0, 1.6, 1.6, (1.0, 0.975, 0.945)),
            ("Studio Fill", 40.0, 10.0, 4.0, 102.0, 4.0, 4.0, (0.93, 0.965, 1.0))):
        data = bpy.data.lights.new(name, "AREA")
        data.shape, data.size, data.size_y = "RECTANGLE", wide, high
        data.energy, data.color = energy, color
        stand(name, data, azimuth, elevation, distance, chest)
    for name, azimuth, elevation, distance, energy, cone, radius in (
            ("Studio Rim", 140.0, 26.0, 3.2, 420.0, 46.0, 0.25), ("Studio Edge", -150.0, 26.0, 3.2, 170.0, 46.0, 0.25),
            ("Studio Backdrop", 0.0, 0.0, 1.0, 700.0, 120.0, 0.4)):
        data = bpy.data.lights.new(name, "SPOT")                # a cone keeps the rims off the paper
        data.energy, data.spot_size, data.spot_blend, data.shadow_soft_size = energy, math.radians(cone), 1.0, radius
        pool = stand(name, data, azimuth, elevation, distance, chest)
    # The last one makes a pool of light on the paper behind the figure, dark towards the edges.
    pool.location, pool.rotation_euler = (0.0, 1.0, 3.4), (math.radians(52.0), 0.0, 0.0)

    def camera(name, target, frame, azimuth=0.0, elevation=4.0):
        """An 85 mm camera that sees *frame* metres from top to bottom at *target*."""
        data = bpy.data.cameras.new(name)
        data.lens, data.sensor_width, data.clip_start = 85.0, 36.0, 0.05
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


# ----- flat curves, in metres on the cutting table ------------------------------------------------------------

def _bezier(*p, n=80):
    """A straight line through two points or a cubic curve through four."""
    p = np.asarray(p, float)
    t = np.linspace(0.0, 1.0, n)[:, None]
    if len(p) == 2:
        return p[0] + t * (p[1] - p[0])
    return (1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1] + 3 * t * t * (1 - t) * p[2] + t ** 3 * p[3]


def _join(*curves):
    return np.vstack([curves[0]] + [c[1:] for c in curves[1:]])


def _arc(curve):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]


def _length(curve):
    return float(_arc(curve)[-1])


def _at(curve, s):
    d = _arc(curve)
    return np.stack([np.interp(s, d, curve[:, k]) for k in range(curve.shape[1])], axis=-1)


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _through(xs, ys):
    """A smooth curve y(x) through the points that never overshoots them (monotone cubic)."""
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    m = np.zeros(len(x))
    for k in range(1, len(x) - 1):
        if d[k - 1] * d[k] > 0:
            a, b = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            m[k] = (a + b) / (a / d[k - 1] + b / d[k])
    m[0], m[-1] = d[0], d[-1]

    def curve(q):
        q = np.asarray(q, float)
        k = np.clip(np.searchsorted(x, q) - 1, 0, len(h) - 1)
        t = (q - x[k]) / h[k]
        return ((2 * t ** 3 - 3 * t * t + 1) * y[k] + (t ** 3 - 2 * t * t + t) * h[k] * m[k]
                + (3 * t * t - 2 * t ** 3) * y[k + 1] + (t ** 3 - t * t) * h[k] * m[k + 1])
    return curve


# ----- a cut piece ----------------------------------------------------------------------------------------------

def _inside(p, ring):
    x, y = p[:, 0], p[:, 1]
    odd = np.zeros(len(p), bool)
    for (x0, y0), (x1, y1) in zip(ring, np.roll(ring, -1, axis=0)):
        if y0 != y1:
            odd ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return odd


def _to_segments(p, a, b):
    """How far each point is from the nearest of the segments a -> b."""
    out = np.full(len(p), 9.0)
    for s, e in zip(a, b):
        d = e - s
        t = np.clip(((p - s) @ d) / max(d @ d, 1e-18), 0.0, 1.0)
        out = np.minimum(out, np.linalg.norm(p - s - t[:, None] * d, axis=1))
    return out


def _mesh_edges(tri):
    return np.unique(np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)


class Cut:
    """A flat piece of cloth, meshed. Its outline is a list of named edges, counter-clockwise, each a curve and a
    number of cells: the two edges of a seam get the same number, so they are sewn vertex to vertex. *crease* is a
    line (u, v0, v1) the mesh follows, where the iron goes."""

    def __init__(self, name, outline, h, crease=None):
        self.name, self.runs, ring = name, {}, []
        for key, curve, cells in outline:
            start = len(ring)
            ring += list(_at(curve, np.linspace(0.0, _length(curve), cells + 1))[:-1])
            self.runs[key] = list(range(start, start + cells + 1))
        n = len(ring)
        ring = np.array(ring)
        for run in self.runs.values():
            run[-1] %= n
        fixed, lines = ring, [(i, (i + 1) % n) for i in range(n)]
        near_a, near_b = ring, np.roll(ring, -1, axis=0)
        if crease:
            u, v0, v1 = crease
            first = int(np.argmin(np.linalg.norm(ring - (u, v0), axis=1)))        # the hem has a vertex on the line
            k = max(2, round((v1 - v0) / h))
            line = np.c_[np.full(k, u), np.linspace(v0, v1, k + 1)[1:]]
            fixed = np.vstack([ring, line])
            chain = [first] + list(range(n, n + k))
            lines = lines + list(zip(chain[:-1], chain[1:]))
            near_a, near_b = np.vstack([near_a, fixed[chain[:-1]]]), np.vstack([near_b, fixed[chain[1:]]])
        lo, hi = ring.min(axis=0), ring.max(axis=0)
        # Columns of points along the grain, the crease one of them, so the cloth bends evenly all along it.
        u0, v0, step = ((lo[0] + hi[0]) / 2, lo[1], h) if not crease else (crease[0], crease[1], (crease[2] - crease[1]) / k)
        wide = h * math.sqrt(3) / 2
        rows, across = int((hi[1] - lo[1]) / step) + 2, int((hi[0] - lo[0]) / wide) + 1
        fill = np.array([(u0 + i * wide, v0 + (j + 0.5 * (i % 2)) * step)
                         for i in range(-across, across + 1) for j in range(-2, rows)])
        fill = fill[_inside(fill, ring)]
        fill = fill[_to_segments(fill, near_a, near_b) > 0.55 * h]
        pts = np.vstack([fixed, fill])
        from mathutils.geometry import delaunay_2d_cdt
        for turn in range(8):                                  # triangulate, then even the points out, eight times
            out = delaunay_2d_cdt([tuple(p) for p in pts], lines, [], 1, 1e-7)
            uv, tri = np.array([tuple(p) for p in out[0]]), np.array(out[2])
            if len(uv) != len(pts):
                raise ValueError(f"{name}: the outline crosses itself")
            if turn == 7:
                break
            e = _mesh_edges(tri)
            e = np.vstack([e, e[:, ::-1]])
            total = np.zeros_like(uv)
            np.add.at(total, e[:, 0], uv[e[:, 1]])
            pts = uv.copy()
            pts[len(fixed):] = (total / np.maximum(np.bincount(e[:, 0], minlength=len(uv)), 1)[:, None])[len(fixed):]
        a, b = uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]]
        back = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0
        tri[back] = tri[back][:, ::-1]
        self.uv, self.tri = uv, tri

    def make(self, xyz, table, flip=False, pressed=None):
        """The Blender object at its starting pose, with the flat piece as its UV map, laid at *table* so no two pieces
        overlap there. *pressed* is the piece folded along its crease: a shape key that gives the rest angles."""
        mesh = bpy.data.meshes.new(self.name)
        tri = self.tri[:, ::-1] if flip else self.tri
        mesh.from_pydata([tuple(map(float, p)) for p in xyz], [], [tuple(map(int, t)) for t in tri])
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        obj = bpy.data.objects.new(self.name, mesh)
        obj["ppf_example"] = EXAMPLE
        bpy.context.scene.collection.objects.link(obj)
        layer = mesh.uv_layers.new(name="Pattern")
        corner = np.empty(len(mesh.loops), int)
        mesh.loops.foreach_get("vertex_index", corner)
        self.table = np.asarray(table, float)
        layer.uv.foreach_set("vector", (self.uv + self.table)[corner].astype("f4").ravel())
        if pressed is not None:
            obj.shape_key_add(name="Basis")
            key = obj.shape_key_add(name="Pressed")
            key.data.foreach_set("co", np.asarray(pressed, "f4").ravel())
            key.value = 0.0
            obj.active_shape_key_index = 0
            sharp = mesh.attributes.new("crease_edge", "FLOAT", "EDGE")       # drawn as the iron leaves it
            ends = np.empty(2 * len(mesh.edges), int)
            mesh.edges.foreach_get("vertices", ends)
            on_line = np.abs(self.uv[ends.reshape(-1, 2), 0]).max(axis=1) < 1e-6
            sharp.data.foreach_set("value", (1.0 * on_line).astype("f4"))
            mesh.attributes.new("sharp_edge", "BOOLEAN", "EDGE").data.foreach_set("value", on_line)
        self.xyz, self.obj = np.asarray(xyz, float), obj
        return self


# ----- dressing the figure: the pieces start in place, near their seams, at their cut size ----------------------

def _section(body, z):
    """The convex outline of the right half of the figure at height z: half the trunk, or one leg."""
    parts = []
    for loop in body.loops(z):
        p = np.asarray(loop)[:, :2]
        q = np.roll(p, -1, axis=0)
        k = p[:, 0] * q[:, 0] < 0
        w = p[k, 0] / (p[k, 0] - q[k, 0])
        cut = p[k] + w[:, None] * (q[k] - p[k])
        parts += [p[p[:, 0] >= 0], cut * (0.0, 1.0)]
    return np.vstack(parts)


TURN = np.linspace(-math.pi, math.pi, 361)[:-1]
WAY = np.c_[np.cos(TURN), np.sin(TURN)]


def _girth_line(reach):
    """The closed convex curve whose extent along each direction of WAY is *reach*."""
    slope = (np.roll(reach, -1) - np.roll(reach, 1)) / (TURN[2] - TURN[0])
    return reach[:, None] * WAY + slope[:, None] * np.c_[-WAY[:, 1], WAY[:, 0]]


def _ring(reach, middle, front, back, length, is_open):
    """The way of the cloth round the figure at one height: the outline let out until the way is *length*. It keeps
    clear of the plane between the legs (x = *middle*); it leaves that inner side at the height *front* along y, runs
    forward, round the outside, and comes back to it at *back*. *is_open*: above the fork, where the way ends on the
    centre plane."""
    low, high = -0.012, 0.12
    for _ in range(40):
        out = (low + high) / 2
        p = np.array(_hull(_girth_line(reach + out)))
        p[:, 0] = np.maximum(p[:, 0], middle)
        k = int(np.argmax(p[:, 1]))
        p = np.vstack([p[k:], p[:k + 1]])                       # from the rearmost point over the inner side to the front
        d = _arc(p)
        m = int(np.argmin(p[:, 1]))
        ends = np.interp((-back, -front), -p[:m + 1, 1], d[:m + 1])
        if is_open:
            flat = d[:m + 1][p[:m + 1, 0] <= p[:m + 1, 0].min() + 1e-4]
            ends = np.clip(ends, flat[0], flat[-1])
        way = d[-1] - (ends[1] - ends[0])
        if way > length:
            high = out
        else:
            low = out
    s = (ends[1] + np.linspace(0.0, way, 401)) % d[-1]
    return _at(p, s)


def _settle(xyz, flat, tri, ties, along, tie_rest, held, plane, middle, body, clear, rounds=1200):
    """Bring a leg of the garment to its cut size round the figure, before the solve: every edge to its length on the
    table and, at the end, no triangle stretched; the edges of a seam a needle's width apart; nothing in the skin or
    across the plane between the legs. *along*: from the first to the second edge of each tie."""
    p, home = xyz.copy(), xyz.copy()
    edges = _mesh_edges(tri)
    rest = np.linalg.norm(flat[edges[:, 0]] - flat[edges[:, 1]], axis=1)
    count = np.maximum(np.bincount(edges.ravel(), minlength=len(p)), 1)[:, None]
    around = np.maximum(np.bincount(tri.ravel(), minlength=len(p)), 1)[:, None]
    local = flat[tri] - flat[tri].mean(axis=1, keepdims=True)
    frame = np.linalg.inv(np.stack([local[:, 1] - local[:, 0], local[:, 2] - local[:, 0]], axis=2))
    row = [(0, 0, 0.0)]                                          # the first row beside the seams of the leg: (vertex, its tie, side)
    for one, side in ((0, -1.0), (1, 1.0)):
        tie_of = {int(i): k for k, i in enumerate(ties[:, one])}
        sewn = set(ties.ravel().tolist())
        row += [(j, tie_of[i], side) for i, j in np.vstack([edges, edges[:, ::-1]]).tolist() if i in tie_of and j not in sewn and flat[i, 1] < -0.1]
    beside, tie_at, side_of = (np.array(c) for c in zip(*row))
    late, last = rounds * 5 // 12, rounds // 4                   # the rounds that end it: true to size, then no more smoothing
    leg = np.isin(edges, ties).all(axis=1) & (flat[edges, 1] < -0.1).all(axis=1)
    line = edges[leg]                                            # along the seams of the leg, and how many neighbours each vertex has there
    beads = np.maximum(np.bincount(line.ravel(), minlength=len(p)), 1)[:, None]
    ends = np.bincount(line.ravel(), minlength=len(p)) < 2

    def done(p):
        """*p* with a needle's width at every stitch, exactly; and whether nothing crosses or is stretched near its limit."""
        from mathutils.bvhtree import BVHTree
        p = p.copy()
        d = p[ties[:, 1]] - p[ties[:, 0]]
        size = np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        short = np.maximum(tie_rest[:, None] / size - 1.0, 0.0) * d / 2
        p[ties[:, 0]] -= short
        p[ties[:, 1]] += short
        p[:, 0] = np.maximum(p[:, 0], middle)
        c = p[tri]
        longest = np.linalg.svd(np.stack([c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]], axis=2) @ frame, compute_uv=False)[:, 0].max()
        tree = BVHTree.FromPolygons(p.tolist(), tri.tolist())
        return p, longest < 1.17 and not body.tree.overlap(tree) and not any(i < j and not set(tri[i]) & set(tri[j]) for i, j in tree.overlap(tree))

    inside = np.array([(1, 1, 1), (2, 2, 0), (0, 2, 2), (2, 0, 2), (4, 1, 1), (1, 4, 1), (1, 1, 4)], float)
    inside /= inside.sum(axis=1, keepdims=True)                  # places in a triangle
    tries = 0
    for turn in [*range(rounds), *range(5 * rounds // 2)]:
        if turn >= rounds and turn % 25 == 0 or turn == 0:       # it goes on until the pieces are fit to start from
            end, good = done(p)
            if good and tries:
                return end
            if turn == 0:                                        # a seam that crumpled does not come straight: once more, stiffer
                p, tries = home.copy(), tries + 1
        step = np.zeros_like(p)
        if turn < rounds - late:
            d = p[edges[:, 1]] - p[edges[:, 0]]
            size = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
            pull = (0.5 * (size - rest) / size)[:, None] * d
            np.add.at(step, edges[:, 0], pull)
            np.add.at(step, edges[:, 1], -pull)
            p = p + 1.5 * step / count
        else:                                                    # each triangle to the nearest one that is hardly strained
            c = p[tri]
            f = np.stack([c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]], axis=2) @ frame
            a, s, b = np.linalg.svd(f, full_matrices=False)
            f = (a * np.clip(s, 0.95, 1.01)[:, None, :]) @ b
            goal = c.mean(axis=1, keepdims=True) + local @ f.transpose(0, 2, 1)
            np.add.at(step, tri, goal - c)
            p = p + 1.4 * step / around
        if turn < rounds - last:                                  # even out the folds while it finds its place
            mean = np.zeros_like(p)
            np.add.at(mean, edges[:, 0], p[edges[:, 1]] - p[edges[:, 0]])
            np.add.at(mean, edges[:, 1], p[edges[:, 0]] - p[edges[:, 1]])
            p = p + 0.12 * mean / count
        mean = np.zeros_like(p)                                  # a seam runs in a fair line, no zigzag
        np.add.at(mean, line[:, 0], p[line[:, 1]] - p[line[:, 0]])
        np.add.at(mean, line[:, 1], p[line[:, 0]] - p[line[:, 1]])
        mean[ends] = 0.0
        p = p + (0.12 if tries < 2 else 0.35) * mean / beads
        d = p[ties[:, 1]] - p[ties[:, 0]]                        # the two edges stay on their own sides of a seam
        d += np.maximum(0.5 * tie_rest - (d * along).sum(axis=1), 0.0)[:, None] * along
        size = np.linalg.norm(d, axis=1)[:, None]
        middle_of = 0.5 * (p[ties[:, 0]] + p[ties[:, 1]])
        p[ties[:, 0]], p[ties[:, 1]] = middle_of - 0.5 * tie_rest[:, None] * d / size, middle_of + 0.5 * tie_rest[:, None] * d / size
        way = side_of[:, None] * along[tie_at]                   # and so does the row beside it: no sharp fold on a seam
        d = ((p[beside] - middle_of[tie_at]) * way).sum(axis=1)
        push = np.zeros_like(p)
        np.add.at(push, beside, np.maximum(0.5 * tie_rest[tie_at] + 0.0012 - d, 0.0)[:, None] * way)
        p = p + (0.5 if turn < rounds - 60 else 1.0) * push / np.maximum(np.bincount(beside, minlength=len(p)), 1)[:, None]
        if turn % 20 == 0:
            near = [body.nearest(x) for x in p]
            q, n = np.array([a for a, _ in near]), np.array([b for _, b in near])
        gap = np.where(p[:, 0] < 0.014, max(0.0028, clear - 0.0022), clear)
        p = p + np.maximum(gap - ((p - q) * n).sum(axis=1), 0.0)[:, None] * n
        if tries > 1:                                            # an edge below may stand up between the vertices
            spots = np.einsum("kj,tjc->tkc", inside, p[tri])
            if turn % 20 == 0:
                near = [body.nearest(x) for x in spots.reshape(-1, 3)]
                under, up = (np.array(c).reshape(spots.shape) for c in zip(*near))
            short = np.maximum(0.0035 - ((spots - under) * up).sum(axis=2), 0.0)
            most = short.argmax(axis=1)
            push = np.zeros_like(p)
            np.add.at(push, tri, np.repeat((short.max(axis=1)[:, None] * up[np.arange(len(tri)), most])[:, None], 3, axis=1))
            p = p + push / np.maximum(np.bincount(tri[short.max(axis=1) > 0].ravel(), minlength=len(p)), 1)[:, None]
        p[:, 0] = np.maximum(p[:, 0], middle)
        p[plane, 0] = middle
        p[held] += (1.0 if turn < rounds - late else 0.05) * (home[held] - p[held])
    return done(p)[0]


# ----- the finished garment -------------------------------------------------------------------------------------
#
# The solver keeps the pieces apart as cut cloth. For the eye they are joined live into one garment: the vertices a
# seam ties together become one, so the cloth is shaded across a seam. What a tailor sews on last (pocket mouths,
# belt loops, stitches, buttons) is laid out on the pattern and follows the cloth from there.

def _nodes(name):
    tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    tree["ppf_example"] = EXAMPLE
    tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    def node(kind, **settings):
        made = tree.nodes.new(kind)
        for key, value in settings.items():
            setattr(made, key, value)
        return made
    return tree, node, tree.links.new


def _new_object(name, mesh):
    obj = bpy.data.objects.new(name, mesh)
    obj["ppf_example"] = EXAMPLE
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _sewn_cloth(name, pieces, sewn, material):
    """One object that joins *pieces* where the seams *sewn* (piece, run, piece, run) tie them, at every frame."""
    parent = {}

    def find(k):
        while parent.setdefault(k, k) != k:
            k = parent[k]
        return k
    for a, run_a, b, run_b in sewn:
        one, two = np.array(run_a), np.array(run_b)
        gap = np.linalg.norm(a.xyz[one] - b.xyz[two], axis=1).sum()
        if np.linalg.norm(a.xyz[one] - b.xyz[two[::-1]], axis=1).sum() < gap:
            two = two[::-1]
        for i, j in zip(one, two):
            parent[find((a.name, int(i)))] = find((b.name, int(j)))
    number = {}
    for piece in pieces:
        ids = np.zeros(len(piece.uv), "i4")
        for i in range(len(ids)):
            if (piece.name, i) in parent:
                ids[i] = number.setdefault(find((piece.name, i)), len(number) + 1)
        piece.obj.data.attributes.new("seam", "INT", "POINT").data.foreach_set("value", ids)
        piece.obj.data.materials.append(material)
    tree, node, link = _nodes(name + " sewing")
    join = node("GeometryNodeJoinGeometry")
    for piece in pieces:
        part = node("GeometryNodeObjectInfo", transform_space="RELATIVE")
        part.inputs["Object"].default_value = piece.obj
        link(part.outputs["Geometry"], join.inputs[0])
    seam = node("GeometryNodeInputNamedAttribute", data_type="INT")
    seam.inputs["Name"].default_value = "seam"
    place = node("GeometryNodeInputPosition")
    mean = node("GeometryNodeFieldAverage", data_type="FLOAT_VECTOR", domain="POINT")
    link(place.outputs[0], mean.inputs[0])
    link(seam.outputs[0], mean.inputs["Group ID"])
    on_seam = node("FunctionNodeCompare", data_type="INT", operation="GREATER_THAN")
    link(seam.outputs[0], next(s for s in on_seam.inputs if s.name == "A" and s.enabled))
    closed = node("GeometryNodeStoreNamedAttribute", data_type="BOOLEAN", domain="POINT")
    closed.inputs["Name"].default_value = "sewn"
    link(join.outputs[0], closed.inputs["Geometry"])
    link(on_seam.outputs[0], closed.inputs["Value"])
    is_closed = node("GeometryNodeInputNamedAttribute", data_type="BOOLEAN")
    is_closed.inputs["Name"].default_value = "sewn"
    move = node("GeometryNodeSetPosition")
    link(closed.outputs[0], move.inputs["Geometry"])
    link(is_closed.outputs[0], move.inputs["Selection"])
    link(mean.outputs[0], move.inputs["Position"])
    merge = node("GeometryNodeMergeByDistance")
    merge.inputs["Distance"].default_value = 1e-5
    link(move.outputs[0], merge.inputs["Geometry"])
    link(is_closed.outputs[0], merge.inputs["Selection"])
    smooth = node("GeometryNodeSetShadeSmooth")
    link(merge.outputs[0], smooth.inputs["Geometry"])
    # Smoothing moves the pattern and the cloth apart beside a seam. The two are kept as they were, for what is laid on.
    kept, table = smooth.outputs[0], node("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR")
    table.inputs["Name"].default_value = "Pattern"
    for word, domain, value in (("laid at", "CORNER", table), ("place", "POINT", node("GeometryNodeInputPosition"))):
        keep = node("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR", domain=domain)
        keep.inputs["Name"].default_value = word
        link(kept, keep.inputs["Geometry"])
        link(value.outputs[0], keep.inputs["Value"])
        kept = keep.outputs[0]
    link(kept, node("NodeGroupOutput").inputs[0])
    cloth = _new_object(name, bpy.data.meshes.new(name))
    sew = cloth.modifiers.new("Sew", "NODES")
    sew.node_group = tree
    fine = cloth.modifiers.new("Smooth", "SUBSURF")
    fine.levels = fine.render_levels = 2
    fine.boundary_smooth = "PRESERVE_CORNERS"
    return cloth


THICK = 0.0012                                                  # the cloth as it is drawn


def _show(name, cloth):
    """The cloth of *cloth* with its thickness. *cloth* itself stays hidden, for the trims to lie on."""
    tree, node, link = _nodes(name + " cloth")
    part = node("GeometryNodeObjectInfo", transform_space="RELATIVE")
    part.inputs["Object"].default_value = cloth
    link(part.outputs["Geometry"], node("NodeGroupOutput").inputs[0])
    obj = _new_object(name, bpy.data.meshes.new(name))
    obj.modifiers.new("Cloth", "NODES").node_group = tree
    thick = obj.modifiers.new("Thickness", "SOLIDIFY")
    thick.thickness, thick.offset, thick.use_rim = THICK, 0.0, True
    tree, node, link = _nodes(name + " cut edge")               # a cut edge is an edge: shaded round it, it draws dark nicks
    bend = node("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN")
    link(node("GeometryNodeInputMeshEdgeAngle").outputs[0], bend.inputs[0])
    bend.inputs[1].default_value = 1.0
    sharp = node("GeometryNodeSetShadeSmooth", domain="EDGE")
    link(node("NodeGroupInput").outputs[0], sharp.inputs["Geometry"])
    link(bend.outputs[0], sharp.inputs["Selection"])
    sharp.inputs["Shade Smooth"].default_value = False
    link(sharp.outputs[0], node("NodeGroupOutput").inputs[0])
    obj.modifiers.new("Cut edge", "NODES").node_group = tree
    cloth.hide_render = True
    cloth.hide_set(True)
    obj.hide_select = True                                      # a click reaches the pieces inside
    return obj


def _lay_on(name, cloth, solids, material):
    """Small solid things drawn on the pattern, (u, v, height over the cloth) and faces each, that lie on the cloth."""
    verts, faces = [], []
    for v, f in solids:
        faces += [tuple(i + len(verts) for i in q) for q in f]
        verts += [tuple(map(float, p)) for p in v]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
    corner = np.empty(len(mesh.loops), int)
    mesh.loops.foreach_get("vertex_index", corner)
    flat = np.array(verts)[:, :2]
    mesh.uv_layers.new(name="Pattern").uv.foreach_set("vector", flat[corner].astype("f4").ravel())
    mesh.materials.append(material)
    obj = _new_object(name, mesh)
    tree, node, link = _nodes(name + " placing")
    given = node("NodeGroupInput")
    part = node("GeometryNodeObjectInfo", transform_space="RELATIVE")
    part.inputs["Object"].default_value = cloth
    where = node("GeometryNodeInputPosition")
    split = node("ShaderNodeSeparateXYZ")
    link(where.outputs[0], split.inputs[0])
    spot = node("ShaderNodeCombineXYZ")
    link(split.outputs[0], spot.inputs[0])
    link(split.outputs[1], spot.inputs[1])
    table, place = (node("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR") for _ in range(2))
    table.inputs["Name"].default_value, place.inputs["Name"].default_value = "laid at", "place"
    beside = node("ShaderNodeVectorMath", operation="ADD")       # a point just on an edge of the cloth may be missed there
    link(spot.outputs[0], beside.inputs[0])
    beside.inputs[1].default_value = (1.7e-5, 1.1e-5, 0.0)
    hits = []
    for at in (spot, beside):
        sample = node("GeometryNodeSampleUVSurface", data_type="FLOAT_VECTOR")
        link(part.outputs["Geometry"], sample.inputs[0])
        link(place.outputs[0], sample.inputs["Value"])
        link(table.outputs[0], sample.inputs["Source UV Map"])
        link(at.outputs[0], sample.inputs["Sample UV"])
        hits.append(sample)
    where = node("GeometryNodeSwitch", input_type="VECTOR")
    link(hits[0].outputs[1], where.inputs["Switch"])
    link(hits[1].outputs[0], where.inputs["False"])
    link(hits[0].outputs[0], where.inputs["True"])
    either = node("FunctionNodeBooleanMath", operation="OR")
    link(hits[0].outputs[1], either.inputs[0])
    link(hits[1].outputs[1], either.inputs[1])
    valid, found = either.outputs[0], []
    for kind in ("GeometryNodeInputPosition", "GeometryNodeInputNormal"):   # from there onto the smooth cloth
        nearest = node("GeometryNodeSampleNearestSurface", data_type="FLOAT_VECTOR")
        link(part.outputs["Geometry"], nearest.inputs[0])
        link(node(kind).outputs[0], nearest.inputs["Value"])
        link(where.outputs[0], nearest.inputs["Sample Position"])
        found.append(nearest.outputs[0])
    # Only out of or into the cloth: a row that is straight on the pattern stays straight along the cloth.
    gap, high, step, on_it = (node("ShaderNodeVectorMath", operation=w) for w in ("SUBTRACT", "DOT_PRODUCT", "SCALE", "ADD"))
    link(found[0], gap.inputs[0])
    link(where.outputs[0], gap.inputs[1])
    link(gap.outputs[0], high.inputs[0])
    link(found[1], high.inputs[1])
    link(found[1], step.inputs[0])
    link(high.outputs["Value"], step.inputs["Scale"])
    link(where.outputs[0], on_it.inputs[0])
    link(step.outputs[0], on_it.inputs[1])
    found[0] = on_it.outputs[0]
    up = node("ShaderNodeVectorMath", operation="NORMALIZE")
    link(found[1], up.inputs[0])
    lift = node("ShaderNodeVectorMath", operation="SCALE")
    link(up.outputs[0], lift.inputs[0])
    link(split.outputs[2], lift.inputs["Scale"])
    total = node("ShaderNodeVectorMath", operation="ADD")
    link(found[0], total.inputs[0])
    link(lift.outputs[0], total.inputs[1])
    move = node("GeometryNodeSetPosition")
    link(total.outputs[0], move.inputs["Position"])
    off = node("FunctionNodeBooleanMath", operation="NOT")      # what would hang over the edge of a piece is left out
    link(valid, off.inputs[0])
    keep = node("GeometryNodeStoreNamedAttribute", data_type="BOOLEAN", domain="POINT")
    keep.inputs["Name"].default_value = "off the cloth"
    link(given.outputs[0], keep.inputs["Geometry"])
    link(off.outputs[0], keep.inputs["Value"])
    link(keep.outputs[0], move.inputs["Geometry"])
    gone = node("GeometryNodeInputNamedAttribute", data_type="BOOLEAN")
    gone.inputs["Name"].default_value = "off the cloth"
    drop = node("GeometryNodeDeleteGeometry")
    link(move.outputs[0], drop.inputs["Geometry"])
    link(gone.outputs[0], drop.inputs["Selection"])
    link(drop.outputs[0], node("NodeGroupOutput").inputs[0])
    obj.modifiers.new("Lay on the cloth", "NODES").node_group = tree
    return obj


def _aside(path, distance):
    """A path moved *distance* to its left."""
    d = np.gradient(path, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
    return path + distance * np.c_[-d[:, 1], d[:, 0]]


def _ribbon(path, section, step=0.004):
    """A strip of cloth along *path*: its section is (distance to the left of the path, height) point by point."""
    path = np.asarray(path, float)
    path = _at(path, np.linspace(0, _length(path), max(2, round(_length(path) / step)) + 1))
    n, m = len(path), len(section)
    verts = np.stack([np.c_[_aside(path, a), np.full(n, b)] for a, b in section], axis=1).reshape(-1, 3)
    faces = [(i * m + j, i * m + j + 1, i * m + m + j + 1, i * m + m + j) for i in range(n - 1) for j in range(m - 1)]
    faces += [tuple(range(m)), tuple(range((n - 1) * m, n * m))[::-1]]
    return verts, faces


def _lip(path, width=0.008, thick=0.0010):
    """A folded edge along *path*, *width* deep to the left, highest at the fold."""
    t = THICK / 2
    return _ribbon(path, [(0.0, -t), (-0.0003, t + 0.4 * thick), (0.0005, t + thick), (width - 0.0008, t + 0.35 * thick), (width, -t)])


def _fly_edge(path, width=0.034, thick=0.0008):
    """The folded edge of a fly along *path*, over the other front. The layer under it runs flat to the row of stitches
    *width* away, and ends in the seam at the end of the path."""
    t, m = THICK / 2, 12
    across = np.linspace(0.0, 1.0, m - 3)[1:]
    verts, faces = _ribbon(path, [(0.0, -t), (-0.0002, t + 0.5 * thick), (0.0005, t + thick), (0.0020, t + 0.96 * thick),
                                  *[(0.0020 + (width - 0.0020) * s, t + 0.96 * thick * (1.0 - s) - 0.0002 * s) for s in across]])
    n = len(verts) // m
    out = np.repeat(1.0 - _smooth((np.linspace(0.0, 1.0, n) - 0.62) / 0.38), m)
    fold = np.repeat(verts[::m, :2], m, axis=0)
    verts[:, :2] = fold + (verts[:, :2] - fold) * (0.06 + 0.94 * out)[:, None]
    verts[:, 2] = np.where(verts[:, 2] > t, t + (verts[:, 2] - t) * (0.2 + 0.8 * out), verts[:, 2])
    sunk = np.repeat(1.0 - _smooth(np.arange(n) / 1.5), m)       # and it goes down into the seam of the waistband
    verts[:, 2] -= 0.0022 * sunk
    return verts, faces


def _bar(path, width, thick):
    """A flat band along *path*, *width* across, with soft edges."""
    t, w = THICK / 2, width / 2
    return _ribbon(path, [(-w, -t), (-w, t + 0.6 * thick), (-w + 0.0006, t + thick), (w - 0.0006, t + thick), (w, t + 0.6 * thick), (w, -t)])


def _stitches(path, long=0.0024, space=0.0009, radius=0.00022, height=0.0):
    """A row of stitches along *path*: short rounded threads that dip into the cloth at both ends."""
    path = np.asarray(path, float)
    out, total = [], _length(path)
    count = max(1, int(total / (long + space)))
    for k in range(count):
        s = (k + 0.5) * total / count + long * np.array((-0.5, -0.3, 0.0, 0.3, 0.5))
        p = _at(path, s)
        side = _aside(p, 1.0) - p
        rise = THICK / 2 + height + radius * np.array((-1.2, 0.3, 0.7, 0.3, -1.2))
        verts = np.concatenate([np.c_[p + radius * c * side, rise + radius * z]
                                for c, z in ((-1.0, 0.0), (0.0, 1.0), (1.0, 0.0))])
        out.append((verts, [(i + 5 * j, i + 1 + 5 * j, i + 6 + 5 * j, i + 5 + 5 * j) for i in range(4) for j in range(2)]))
    return out


def _facing(path, depth, thick=0.0010):
    """The second layer behind an edge: cloth turned in along *path*, *depth* deep to the left."""
    t = THICK / 2
    inner = [(d, -t - thick) for d in np.linspace(0.0009, depth - 0.0006, max(2, round(depth / 0.005) + 1))]
    return _ribbon(path, [(0.0003, -0.5 * t), (0.0003, -t - 0.5 * thick), *inner, (depth, -t - 0.5 * thick), (depth, -0.5 * t)][::-1])


def _buttonhole(u, v, long, base, away=1.0):
    """The edge of a buttonhole that begins under a button at (u, v) and runs *long* to one side, worked in thread."""
    a, w = np.linspace(0.5 * math.pi, 1.5 * math.pi, 9), 0.0011
    ends = np.vstack([np.c_[np.cos(a), np.sin(a)] * w + (0.004, 0.0), -np.c_[np.cos(a), np.sin(a)] * w + (long, 0.0)])
    path = np.vstack([ends, ends[:1]]) * (away, 1.0) + (u, v)
    return _stitches(path, long=0.0011, space=0.0, radius=0.00055, height=base)


def _button_thread(u, v, high):
    """The thread that holds a button: two short bars across its four holes, *high* over the cloth."""
    return [s for d in (-0.0013, 0.0013) for s in _stitches(_bezier((u - 0.0022, v + d), (u + 0.0022, v + d)), long=0.0044, space=0.0, radius=0.0005, height=high)]


def _button(u, v, radius=0.0085, height=0.0030, base=0.0):
    """A turned button with a rim and four holes' worth of thread in its dish."""
    t = THICK / 2 + base
    rows = [(0.0, t - 0.0002), (0.9, t), (1.0, t + 0.35 * height), (0.97, t + 0.85 * height), (0.86, t + height),
            (0.72, t + 0.80 * height), (0.5, t + 0.62 * height), (0.0, t + 0.58 * height)]
    around = np.linspace(0, 2 * math.pi, 32, endpoint=False)
    verts = [(u + radius * r * math.cos(a), v + radius * r * math.sin(a), z) for r, z in rows for a in around]
    faces = [(i * 32 + j, i * 32 + (j + 1) % 32, i * 32 + 32 + (j + 1) % 32, i * 32 + 32 + j) for i in range(len(rows) - 1) for j in range(32)]
    return np.array(verts), faces


def _cloth_material(name, colour, twill=0.22, thread=2000.0, melange=0.5, relief=0.12, roughness=0.9, sheen=0.15, pitch=0.0010):
    """Woven cloth on the pattern's own grain: a twill that rises to the right, its lines *pitch* metres apart, a mix of
    lighter and darker yarn, a soft surface."""
    material = bpy.data.materials.new(name)
    material["ppf_example"] = EXAMPLE
    material.diffuse_color = (*colour, 1.0)
    material.use_nodes = True
    nodes, link = material.node_tree.nodes, material.node_tree.links.new
    shader = nodes["Principled BSDF"]
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Specular IOR Level"].default_value = 0.25
    shader.inputs["Sheen Weight"].default_value = sheen
    shader.inputs["Sheen Roughness"].default_value = 0.4
    grain = nodes.new("ShaderNodeUVMap")
    grain.uv_map = "Pattern"
    # The pieces that are cut turned over lie below v = 0: there u runs the other way.
    part, side, turned = nodes.new("ShaderNodeSeparateXYZ"), nodes.new("ShaderNodeMath"), nodes.new("ShaderNodeMath")
    side.operation, turned.operation = "SIGN", "MULTIPLY"
    link(grain.outputs[0], part.inputs[0])
    link(part.outputs["Y"], side.inputs[0])
    link(part.outputs["X"], turned.inputs[0])
    link(side.outputs[0], turned.inputs[1])
    across = nodes.new("ShaderNodeCombineXYZ")
    link(turned.outputs[0], across.inputs["X"])
    link(part.outputs["Y"], across.inputs["Y"])
    steep = nodes.new("ShaderNodeMapping")
    steep.inputs["Scale"].default_value = (-0.866, 0.5, 1.0)     # 60 degrees
    link(across.outputs[0], steep.inputs["Vector"])
    lines = nodes.new("ShaderNodeTexWave")
    lines.bands_direction = "DIAGONAL"
    lines.inputs["Scale"].default_value = 0.2 * math.pi / pitch
    lines.inputs["Distortion"].default_value = 0.6
    link(steep.outputs[0], lines.inputs["Vector"])
    along = nodes.new("ShaderNodeMapping")
    along.inputs["Scale"].default_value = (1.0, 0.06, 1.0)
    link(grain.outputs[0], along.inputs["Vector"])
    yarn = nodes.new("ShaderNodeTexNoise")
    yarn.inputs["Scale"].default_value = thread
    yarn.inputs["Detail"].default_value = 2.0
    link(along.outputs[0], yarn.inputs["Vector"])

    def shade(factor, low, high, before=None):
        blend_node = nodes.new("ShaderNodeMix")
        blend_node.data_type = "RGBA"
        if before is not None:
            blend_node.blend_type = "MULTIPLY"
            blend_node.inputs["Factor"].default_value = 1.0
            ramp = shade(factor, low, high)
            link(before, blend_node.inputs["A"])
            link(ramp, blend_node.inputs["B"])
        else:
            link(factor, blend_node.inputs["Factor"])
            blend_node.inputs["A"].default_value = low
            blend_node.inputs["B"].default_value = high
        return blend_node.outputs["Result"]
    c = np.array(colour)
    base = shade(yarn.outputs["Fac"], (*(c * (1 - melange)), 1.0), (*(c * (1 + melange)), 1.0))
    base = shade(lines.outputs["Fac"], (1 - twill,) * 3 + (1.0,), (1.0, 1.0, 1.0, 1.0), base)
    link(base, shader.inputs["Base Color"])
    relief_bump = nodes.new("ShaderNodeBump")
    relief_bump.inputs["Strength"].default_value = relief
    relief_bump.inputs["Distance"].default_value = 0.0004
    link(lines.outputs["Fac"], relief_bump.inputs["Height"])
    link(relief_bump.outputs["Normal"], shader.inputs["Normal"])
    return material


def _plain_material(name, colour, roughness=0.6, metal=0.0):
    material = bpy.data.materials.new(name)
    material["ppf_example"] = EXAMPLE
    material.diffuse_color = (*colour, 1.0)
    material.use_nodes = True
    shader = material.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*colour, 1.0)
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metal
    return material


# ----- the draft ------------------------------------------------------------------------------------------------

HEM, RISE, BAND = 0.046, 0.014, 0.038       # hem over the floor; the fork below the crotch; height of the waistband
DART = 0.018                                # what the pocket mouth takes out of the front at the waist
SIDE = -0.004                                # the waist at the side seam: lower, so the leg hangs from the side
WAISTED = 0.010                             # how far each side seam comes in from the hip to the waist
DARTED = 0.076                              # the length of the back dart, down to the welt pocket
SCOOP = (0.004, -0.010)                     # how deep the crotch curves are cut in, front and back
DIP = (0.016, -0.004)                       # the hem over the instep and at the heel, against the seams
LIFT = 0.034                                # how much the waist rises to the centre back
MIDDLE = 0.0023                             # half the gap between the two legs, and between the halves of a centre seam


def _draft(waist, hip, hip_level, body_rise, inseam, hip_ease, fork, seat_angle, knee, hem):
    """The trouser block, front and back of one leg: {name: curve}, with v = 0 at the fork and u = 0 on the crease.

    The front is cut straight at the centre with a short fork. The back carries what sits behind the figure: a long
    fork, a centre seam that leans over the seat, and a waist that rises to the centre back. A man's waist is smaller
    than his hip mostly behind, so a dart over the back pocket and the lean of the centre seam take most of the
    difference, the pocket mouth some, and the side seams little: they run in one gentle curve."""
    quarter = (hip + hip_ease) / 4
    top = body_rise
    f_hip, b_hip = quarter - 0.008, quarter + 0.008
    f_fork, b_fork = fork * 0.36, fork * 0.64
    f_width = f_hip + f_fork
    f_in, f_side = -f_width / 2, f_width / 2
    centre = f_in + f_fork
    kn, hm = -inseam / 2 + 0.045, -inseam
    front = {}
    f_top = np.array((centre + 0.008, top - 0.006))
    front["rise"] = _join(_bezier(f_top, (centre, 0.085)),
                          _bezier((centre, 0.085), (centre, 0.030 - SCOOP[0]), (f_in + 0.80 * f_fork, 0.0), (f_in, 0.0)))
    f_out = (f_side - WAISTED, top + SIDE)
    lo = hip_level
    come_in = lambda v: WAISTED * np.clip((v - lo) / (top + SIDE - lo), 0.0, 1.0) ** 1.6
    bends = lo + (top + SIDE - lo) * np.array((0.0, 0.25, 0.5, 0.75, 1.0))
    side = _through([hm, kn, -0.06, 0.04, *bends], [hem * .5 - .0075, knee * .5 - .0075, f_side - .012, f_side - 0.0025, *(f_side - come_in(bends))])
    v = np.linspace(hm, f_out[1], 200)
    front["side"] = np.c_[side(v), v]
    inside = _through([hm, kn, -0.16, -0.05, 0.0], [-hem * .5 + .0075, -knee * .5 + .0075, -knee * .5 - 0.004, f_in + 0.015, f_in])
    v = np.linspace(hm, 0.0, 160)
    front["inseam"] = np.c_[inside(v), v]
    # The slant pocket: the front is cut away along its mouth and a hip piece fills the corner. The two edges close
    # DART less than the whole at the waist: here goes the front's shaping, where a tailor hides it.
    low = 0.118
    beside = np.array((float(side(low)), low))
    corner = beside - (0.013, 0.0)
    mouth = np.array((f_out[0] - DART - 0.050, f_out[1] - 0.001))
    away = math.sqrt(max(np.sum((mouth - corner) ** 2) - (mouth[0] + DART - corner[0]) ** 2, 1e-6))
    behind = np.array((mouth[0] + DART, corner[1] + away))
    whole = front["side"]
    front["side"] = np.vstack([whole[whole[:, 1] < low - 1e-6], beside])
    front["hip side"] = np.vstack([beside, whole[whole[:, 1] > low + 1e-6]])
    front["mouth"], front["behind"] = _bezier(corner, mouth), _bezier(behind, corner)
    front["corner"] = _bezier(beside, corner)
    front["hip waist"] = _bezier(f_out, behind)
    front["waist"] = _bezier(mouth, f_top)
    front["whole side"] = whole
    f_waist = _length(front["waist"]) + _length(front["hip waist"])
    # The back.
    b_waist = waist / 2 - f_waist
    b_width = b_hip + b_fork
    b_in, b_side = -b_width * 0.555, b_width * 0.445
    drop = 0.010
    for _ in range(6):                                          # the back inseam ends lower, so both inseams are as long
        inside = _through([hm, kn, -0.18, -0.06 - drop, -drop], [-hem * .5 - .0075, -knee * .5 - .0075, -knee * .5 - 0.024, b_in + 0.020, b_in])
        v = np.linspace(hm, -drop, 160)
        back_in = np.c_[inside(v), v]
        drop += 0.8 * (_length(back_in) - _length(front["inseam"]))
    lean = math.tan(math.radians(seat_angle))
    seat = np.array((b_in + b_fork, 0.105))
    b_top = np.array((seat[0] + (top + LIFT - seat[1]) * lean, top + LIFT))
    dirn = np.array((lean, 1.0)) / math.hypot(lean, 1.0)
    back = {"inseam": back_in, "drop": drop}
    back["rise"] = _join(_bezier(b_top, seat), _bezier(seat, seat - (0.075 + SCOOP[1]) * dirn, (b_in + 0.68 * b_fork, -drop), (b_in, -drop)))
    rise_side = SIDE
    for _ in range(8):                                          # both side seams are as long
        b_out = np.array((b_side - WAISTED, top + rise_side))
        curve = lo + (b_out[1] - lo) * np.array((0.0, 0.25, 0.5, 0.75, 1.0))
        come_in = WAISTED * np.linspace(0.0, 1.0, 5) ** 1.6
        side = _through([hm, kn, -0.06, 0.04, *curve], [hem * .5 + .0075, knee * .5 + .0075, b_side - .013, b_side - 0.0025, *(b_side - come_in)])
        v = np.linspace(hm, b_out[1], 200)
        back["side"] = np.c_[side(v), v]
        rise_side += 0.9 * (_length(whole) - _length(back["side"]))
    line = _bezier(b_out, b_top)
    opening = _length(line) - b_waist
    if not 0.006 < opening < 0.040:
        raise ValueError(f"the back dart would open {opening * 1e3:.0f} mm: this waist and hip need another block")
    way = (b_top - b_out) / _length(line)                       # from the side to the centre
    heart = b_out + (0.5 * _length(line) + 0.004) * way
    tip = heart + DARTED * np.array((-way[1], way[0]))
    out, inn = heart - 0.5 * opening * way, heart + 0.5 * opening * way
    back["waist out"], back["dart out"] = _bezier(b_out, out), _bezier(out, tip)
    back["dart in"], back["waist in"] = _bezier(tip, inn), _bezier(inn, b_top)
    back["waist"], back["tip"], back["opening"] = line, tip, opening
    back["whole side"] = back["side"]
    cut = _length(front["side"])
    d = _arc(back["side"])
    back["hip side"] = np.vstack([_at(back["side"], cut), back["side"][d > cut + 1e-6]])
    back["side"] = np.vstack([back["side"][d < cut - 1e-6], _at(back["side"], cut)])
    front["drop"] = 0.0
    return front, back


def _across(piece, v):
    """The left and right edge of a piece at height v."""
    left = _join(piece["inseam"], piece["rise"][::-1])
    k = np.r_[True, np.diff(np.maximum.accumulate(left[:, 1])) > 1e-9]
    left = left[k]
    return np.interp(v, left[:, 1], left[:, 0]), np.interp(v, piece["whole side"][:, 1], piece["whole side"][:, 0])


def _finish(pieces, sewn, legs, bands, front, back, top):
    """Join the pieces for the eye and lay on what is sewn on last."""
    wool = _cloth_material("Trousers wool", COLOUR, melange=0.35, pitch=0.0008)
    dark = _plain_material("Trousers shadow", (0.006, 0.006, 0.007), 1.0)
    thread = _plain_material("Trousers thread", tuple(1.25 * c for c in COLOUR), 0.7)
    horn = _plain_material("Trousers button", (0.030, 0.024, 0.020), 0.30)
    cloth = _sewn_cloth("Trousers cloth", pieces, sewn, wool)
    _show("Trousers", cloth)
    strips, slits, rows, buttons = [], [], [], []

    def on(piece, solids):
        x, y = piece.table
        return [(np.asarray(v) + (x, y, 0.0), f) for v, f in solids]
    for tag in ("L", "R"):
        f, b = legs["Front", tag], legs["Back", tag]
        # The slant pocket: the front's folded edge from the waist to the side seam, over the hip.
        mouth = front["mouth"][::-1]
        mouth = _aside(_bezier(mouth[0] - (0, 0.002), mouth[-1] + (0, 0.002)), -0.0010)
        strips += on(f, [_lip(mouth[::-1])])
        rows += on(f, _stitches(_at(_aside(mouth[::-1], 0.006), np.linspace(0.012, _length(mouth) - 0.012, 60)), height=0.0006))
        for s in (0.012, _length(mouth) - 0.012):                # the bars that close it above and below
            p = _at(mouth, np.array([s]))[0]
            rows += on(f, _stitches(_bezier(p + (0.0002, 0), p - (0.0065, 0.0015)), long=0.0012, space=0.0, radius=0.0004, height=0.0014))
        # The back pocket: two narrow welts, closed, square to the crease and level with the waist.
        c = np.array((0.5 * (back["waist"][0, 0] + back["waist"][-1, 0]) + 0.000, top - 0.084))
        tilt = np.array((1.0, 0.35 * (back["waist"][0, 1] - back["waist"][-1, 1]) / (back["waist"][0, 0] - back["waist"][-1, 0])))
        ends = [c - 0.0675 * tilt, c + 0.0675 * tilt]
        ends[1] = ends[1] - (0, 0.006)                           # drawn bowed: beside the point of the dart it lies straight
        line = _bezier(ends[0], ends[0] + (c - ends[0]) * 2 / 3, ends[1] + (c - ends[1]) * 2 / 3, ends[1])
        for shift in (-0.0031, 0.0031):
            strips += on(b, [_bar(line + (0, shift), 0.0056, 0.0011)])
        slits += on(b, [_bar(line, 0.0012, 0.0002)])
        for e in ends:
            rows += on(b, _stitches(_bezier(e - (0, 0.0062), e + (0, 0.0062)), long=0.0012, space=0.0, radius=0.0004, height=0.0009))
        if tag == "L":
            buttons += on(b, [_button(*(c - (0, 0.020)), radius=0.0072, height=0.0026)])
            rows += on(b, _button_thread(*(c - (0, 0.020)), 0.0018))
    # The fly laps left over right, stitched in a J.
    f = legs["Front", "L"]
    fly = front["rise"]
    fly = fly[fly[:, 1] > 0.100]
    fly = _join(fly[:-1], fly[-1:])
    strips += on(f, [_fly_edge(_at(_aside(fly, 0.0010), np.linspace(0.0005, _length(fly), 40)))])
    x = fly[-1, 0]
    rows += on(f, _stitches(_join(_bezier((fly[0, 0] + 0.036, top - 0.002), (x + 0.036, 0.150)),
                                  _bezier((x + 0.036, 0.150), (x + 0.036, 0.118), (x + 0.020, 0.106), (x + 0.0015, 0.101)))))
    # The waistband: the left end laps over and buttons, eight loops for a belt.
    t = THICK / 2
    grid = 12
    verts, faces = [], []
    for i in range(grid + 1):                                   # the lap, thick at its end and running out to the left
        u = -0.045 + 0.070 * i / grid
        inset = max(0.0, 0.004 - (u + 0.045)) ** 2 / 0.004 + 0.0008
        rise = 0.0014 * (1.0 - _smooth((u + 0.005) / 0.035))
        for v, z in ((inset, -t), (inset, t + 0.6 * rise), (inset + 0.0006, t + rise), (BAND / 2, t + rise),
                     (BAND - inset - 0.0006, t + rise), (BAND - inset, t + 0.6 * rise), (BAND - inset, -t)):
            verts.append((u, v, z))
    faces = [(i * 7 + j, i * 7 + j + 1, i * 7 + 8 + j, i * 7 + 7 + j) for i in range(grid) for j in range(6)] + [tuple(range(7))]
    strips += on(bands["R"], [(np.array(verts), faces)])
    buttons += on(bands["R"], [_button(-0.030, BAND / 2, base=0.0014)])
    rows += on(bands["R"], _buttonhole(-0.034, BAND / 2, 0.024, 0.0014) + _button_thread(-0.030, BAND / 2, 0.0034))
    # Inside: the hems turned up, the band lined.
    for tag in ("L", "R"):
        for name in ("Front", "Back"):
            piece = legs[name, tag]
            strips += on(piece, [_facing(piece.uv[piece.runs["hem in"] + piece.runs["hem out"][1:]], 0.035)])
        lo, hi = bands[tag].uv[:, 0].min(), bands[tag].uv[:, 0].max()
        strips += on(bands[tag], [_facing(_bezier((hi - 0.012, BAND - 0.0012), (lo + 0.012, BAND - 0.0012)), BAND - 0.003)])
    half = bands["L"].uv[:, 0].max()
    for u in (0.24, 0.47, 0.73, 0.955):
        for sign in (-1, 1):
            strips += on(bands["L" if sign > 0 else "R"], [_belt_loop(sign * u * half)])
    _lay_on("Trousers trims", cloth, strips, wool)
    _lay_on("Trousers slits", cloth, slits, dark)
    _lay_on("Trousers stitches", cloth, rows, thread)
    _lay_on("Trousers buttons", cloth, buttons, horn)
    for piece in pieces:                                        # they lie inside the finished cloth and stay selectable
        piece.obj.hide_render = True


def _belt_loop(u, width=0.0095, thick=0.0012):
    """A belt loop across the band, caught at its foot and its head and standing off a little between them."""
    v = np.linspace(0.0008, BAND - 0.0004, 14)
    s = (v - v[0]) / (v[-1] - v[0])
    lift = 0.0005 * _smooth(np.minimum(s, 1 - s) / 0.22)
    w = width / 2
    verts, m = [], 6
    for a, z in zip(v, lift):
        for x, y in ((-w, 0.0), (-w, 0.7 * thick), (-w + 0.0007, thick), (w - 0.0007, thick), (w, 0.7 * thick), (w, 0.0)):
            verts.append((u - x, a, THICK / 2 + z + y))
    faces = [(i * m + j, i * m + (j + 1) % m, i * m + m + (j + 1) % m, i * m + m + j) for i in range(len(v) - 1) for j in range(m)]
    return np.array(verts), faces + [tuple(range(m)), tuple(range((len(v) - 1) * m, len(v) * m))[::-1]]


def _dart(front, v):
    """How much of the front's width the pocket mouth takes away at height v."""
    m, b = front["mouth"], front["behind"][::-1]
    return np.where(v > m[0, 1], np.interp(v, b[:, 1], b[:, 0]) - np.interp(v, m[:, 1], m[:, 0]), 0.0)


def _back_dart(back, v):
    """The two edges of the back dart at height v; below its point, twice the same."""
    a, b = back["dart in"], back["dart out"][::-1]
    return np.interp(v, a[:, 1], a[:, 0]), np.interp(v, b[:, 1], b[:, 0])


def build(n: int = 56, hip_ease: float = 0.08, frame_count: int = 130):
    """Tailored trousers.

    Wool trousers cut flat from a drafted block, front, back and waistband, and sewn round a dressed figure: fly,
    seat, inseams, side seams and waist, with a pressed crease.
    """
    check(n, hip_ease)
    solver = _resolve_solver()
    solver.clear()
    _remove_example_data()
    h = 0.6 / n
    # ----- the figure, dressed in a shirt and lace-up shoes. Under the waistband the cloth meets a plain form, not shown.
    body = build_body("male", name="Trousers figure", bridged_seat=True)
    figure = solver.create_group("Figure", "STATIC")
    waist_z = body.landmarks["waist_z"]
    seam_z = waist_z - BAND + 0.002                              # where the waistband is sewn on
    tee = body.tee(bottom=seam_z + 0.010, lift=0.0055, name="Trousers waist form")
    shown = (body.shirt(bottom=seam_z + 0.010, name="Trousers shirt"), body.shoes(name="Trousers shoes"))
    shoes = shown[1]
    socks = _plain_material("Trousers socks", (0.030, 0.032, 0.038), 0.95)
    body.obj.data.materials.append(socks)
    for face in body.obj.data.polygons:
        if face.center[2] < 0.25:
            face.material_index = len(body.obj.data.materials) - 1
    for obj in (body.obj, tee, shoes):
        obj["ppf_example"] = EXAMPLE
        figure.add(obj.name)
    for obj in shown:
        obj["ppf_example"] = EXAMPLE
    tee.display_type = "BOUNDS"                                 # the solver needs it, the eye does not
    tee.hide_render = True
    dressed = _Dressed(body, [shoes])
    # ----- the tape measure
    worn = np.array([v.co[:] for v in tee.data.vertices])
    worn = worn[(np.abs(worn[:, 2] - (waist_z - 0.012)) < 0.012) & (np.abs(worn[:, 0]) < 0.2)][:, :2]
    waist = _hull_perimeter(worn) + 0.004                       # over the shirt, snug
    hip = max(body.circumference(z) for z in np.linspace(body.landmarks["crotch_z"] + 0.04, waist_z - 0.1, 12))
    fork_z = body.landmarks["crotch_z"] - RISE
    hip_z = body.landmarks["hip_z"] + 0.005
    front, back = _draft(waist, hip, hip_z - fork_z, seam_z - fork_z, fork_z - HEM, hip_ease, **BLOCK)
    # ----- cut
    cells = lambda *c: max(3, round(sum(map(_length, c)) / len(c) / h))
    fine = min(h, 0.016)                                        # the waist is cut fine at any size, to go round the figure
    close = lambda c: max(2, round(_length(c) / fine))
    count = {k: cells(front[k], back[k]) for k in ("inseam", "side", "hip side")}
    top, foot = seam_z - fork_z, HEM - fork_z
    cuts, mouth = {}, cells(front["mouth"])
    for name, piece, iron in (("Front", front, (0.0, foot + DIP[0], top - 0.055)), ("Back", back, (0.0, foot + DIP[1], 0.10))):
        x0, x1 = piece["inseam"][0, 0], piece["side"][0, 0]
        dip = foot + DIP[name == "Back"]      # the hem slopes down to the heel
        outline = [("hem in", _bezier((x0, foot), (0.5 * x0, foot), (0.3 * x0, dip), (0, dip)), cells(_bezier((x0, 0), (0, 0)))),
                   ("hem out", _bezier((0, dip), (0.3 * x1, dip), (0.5 * x1, foot), (x1, foot)), cells(_bezier((0, 0), (x1, 0)))),
                   ("side", piece["side"], count["side"]),
                   *([("corner", piece["corner"], 1), ("mouth", piece["mouth"], mouth), ("waist", piece["waist"], close(piece["waist"]))]
                     if name == "Front" else
                     [("hip side", piece["hip side"], count["hip side"]), ("waist out", piece["waist out"], close(piece["waist out"])),
                      ("dart out", piece["dart out"], cells(piece["dart in"])), ("dart in", piece["dart in"], cells(piece["dart in"])),
                      ("waist in", piece["waist in"], close(piece["waist in"]))]),
                   ("rise", piece["rise"], cells(piece["rise"])), ("inseam", piece["inseam"][::-1], count["inseam"])]
        cuts[name] = (outline, iron)
    f, b = Cut("Front", cuts["Front"][0], h, cuts["Front"][1]), Cut("Back", cuts["Back"][0], h, cuts["Back"][1])
    c = Cut("Hip", [("corner", front["corner"][::-1], 1), ("side", front["hip side"], count["hip side"]),
                    ("waist", front["hip waist"], close(front["hip waist"])), ("mouth", front["behind"], mouth)], h)
    # ----- dress one leg: every height of the pattern goes round the figure at its own height
    heights = np.linspace(foot, top, 90)
    heel = np.array([v.co[:2] for v in shoes.data.vertices if v.co[0] > 0 and v.co[1] > 0.0 and 0.06 < v.co[2] < 0.09])
    reach = np.array([(np.vstack([_section(body, max(z, 0.10)), heel] if z < 0.12 else [_section(body, z)]) @ WAY.T).max(axis=0)
                      for z in heights + fork_z])                # the hem falls outside the heel of the shoe
    legs = heights < -0.02
    for j in range(len(WAY)):                                   # the leg falls straight from the seat and the thigh
        keep = []
        for i in np.where(legs)[0]:
            while len(keep) > 1 and ((reach[keep[-1], j] - reach[keep[-2], j]) * (heights[i] - heights[keep[-2]])
                                     <= (reach[i, j] - reach[keep[-2], j]) * (heights[keep[-1]] - heights[keep[-2]])):
                keep.pop()
            keep.append(i)
        reach[legs, j] = np.interp(heights[legs], heights[keep], reach[keep, j])
    for _ in range(10):
        reach[1:-1] = (reach[:-2] + 2 * reach[1:-1] + reach[2:]) / 4
    hull = np.vstack([np.abs(worn[:, :1]) * (1.0, 0.0) + worn[:, 1:] * (0.0, 1.0), (0.0, worn[:, 1].min()), (0.0, worn[:, 1].max())])
    band_reach = (hull @ WAY.T).max(axis=0)
    drop = back["drop"]
    level = lambda v: v - drop * (1.0 - _smooth(np.abs(v) / 0.15))                  # the back's height for the front's
    rings = []
    corner = np.array([(lambda q: (q[q[:, 0] < 0.012][:, 1].min(), q[q[:, 0] < 0.012][:, 1].max()))(_section(body, z))
                       if z > fork_z + RISE + 0.002 else (np.nan, np.nan) for z in heights + fork_z])
    for i, v in enumerate(heights):
        (l0, r0), (l1, r1) = _across(front, v), _across(back, float(level(v)))
        r0 = r0 - float(_dart(front, v))
        r1 = r1 - float(np.subtract(*_back_dart(back, level(v))[::-1]))
        long = r0 - l0 + r1 - l1
        w = _smooth((v - (top - 0.05)) / 0.05)
        shape = (1 - w) * reach[i] + w * band_reach
        inner_f, inner_b = -0.017, -0.013
        if v > 0:
            t = _smooth(v / 0.085)
            inner_f, inner_b = inner_f - 0.12 * t, inner_b + 0.16 * t
            if not np.isnan(corner[i, 0]):
                inner_f, inner_b = min(inner_f, corner[i, 0] - 0.004), max(inner_b, corner[i, 1] + 0.004)
        else:
            t = v / foot
            inner_f, inner_b = inner_f + 0.030 * t, inner_b + 0.030 * t
        rings.append(np.c_[_ring(shape, MIDDLE, inner_f, inner_b, long + 2 * MIDDLE, v > 0), np.full(401, fork_z + v)])
    rings = np.array(rings)

    def place(cut, piece, is_back):
        u, v = cut.uv.T
        left, right = _across(piece, v)
        gap = 0.0
        if not is_back:
            right = right - _dart(front, v)
            if cut is c:
                u = u - _dart(front, v)
            gap = np.where(v > front["mouth"][0, 1], MIDDLE if cut is c else -MIDDLE, 0.0) * (1.0 if cut is c else (u - left) / (right - left))
        else:
            a, d = _back_dart(back, v)
            right = right - (d - a)
            split = v > back["tip"][1] + 1e-6
            beyond = split & (u > 0.5 * (a + d))
            u = u - np.where(beyond, d - a, 0.0)
            near = MIDDLE * np.minimum((d - a) / (2 * MIDDLE), 1.0)     # its edges start a needle apart, less by the point
            gap = np.where(beyond, near * (right - u) / np.maximum(right - a, 1e-6), np.where(split, -near * (u - left) / np.maximum(a - left, 1e-6), 0.0))
        t = (u + gap - left) / np.maximum(right - left, 1e-6)
        ups = np.interp(u, *(lambda c: (c[:, 0], c[:, 1]))(piece["waist"][::-1] if cut is not c else piece["hip waist"][::-1]))
        w = v + (drop * (1.0 - _smooth(np.abs(v + drop) / 0.15)) if is_back else 0.0)
        w = np.where(w > 0, w * top / np.where(v > 0, ups, top), w)
        (l0, r0), (l1, r1) = _across(front, w), _across(back, level(w))
        r0 = r0 - _dart(front, w)
        r1 = r1 - np.subtract(*_back_dart(back, level(w))[::-1])
        share = (r0 - l0) / (r0 - l0 + r1 - l1)
        seam = MIDDLE / (r0 - l0 + r1 - l1)                     # the two edges of a side seam start a little apart
        s = np.clip(1.0 - t * (1.0 - share - seam) if is_back else t * (share - seam), 0, 1) * 400
        i = np.clip((w - foot) / (top - foot) * (len(heights) - 1), 0, len(heights) - 1 - 1e-9)
        row, col = i.astype(int), np.minimum(s.astype(int), 399)
        p, q = (i - row)[:, None], (s - col)[:, None]
        return ((1 - p) * ((1 - q) * rings[row, col] + q * rings[row, col + 1])
                + p * ((1 - q) * rings[row + 1, col] + q * rings[row + 1, col + 1]))

    parts = (f, c, b)
    start = np.vstack([place(f, front, False), place(c, front, False), place(b, back, True)])
    at_f, at_c, at_b, end = np.cumsum([0] + [len(p.uv) for p in parts])
    flat = np.vstack([p.uv for p in parts])
    tri = np.vstack([p.tri + o for p, o in zip(parts, (at_f, at_c, at_b))])
    ties, along, apart = [], [], []
    for one, run_a, o, two, run_b, q, way in ((f, "side", at_f, b, "side", at_b, (0, 1, 0)), (f, "inseam", at_f, b, "inseam", at_b, (0, 1, 0)),
                                              (c, "side", at_c, b, "hip side", at_b, (0, 1, 0)), (f, "mouth", at_f, c, "mouth", at_c, (0.6, 0.8, 0)),
                                              (f, "corner", at_f, c, "corner", at_c, (0, 0, 1))):
        back_to_front = run_a in ("mouth", "corner")            # the two edges of the pocket run against each other
        ties += [(i + o, j + q) for i, j in zip(one.runs[run_a], two.runs[run_b][::-1 if back_to_front else 1])]
        along += [way] * len(one.runs[run_a])
    apart = [2 * MIDDLE] * len(ties)
    for i, j in zip(b.runs["dart in"][1:], b.runs["dart out"][::-1][1:]):
        ties.append((i + at_b, j + at_b))
        along.append((1, 0, 0))
        apart.append(min(2 * MIDDLE, float(np.linalg.norm(b.uv[i] - b.uv[j]))))
    centre = np.array(f.runs["rise"] + [k + at_b for k in b.runs["rise"]])
    held = np.array([k + o for p, o in zip(parts, (at_f, at_c, at_b)) for key, run in p.runs.items() if key.startswith("waist") for k in run])
    spot = _settle(start, flat, tri, np.array(ties), np.array(along, float), np.array(apart), held, centre, MIDDLE, dressed, 0.005 + 0.8 * max(h * h - 0.0004, 0.0),   # coarse cloth stands further off
                   rounds=round(1200 * max(1.0, 0.0107 / h)))   # and fine cloth takes longer to settle
    # ----- the pieces
    wool = solver.create_group("Wool", "SHELL")
    firm = solver.create_group("Waistband", "SHELL")
    folded = lambda cut, sign: _press(cut, sign, top)
    pieces, legs_ = [], {}
    for side, m, tag in ((1, 1.0, "L"), (-1, -1.0, "R")):
        for k, (cut, xyz, sign) in enumerate(((f, spot[:at_c], 1.0), (b, spot[at_b:], -1.0), (c, spot[at_c:at_b], 1.0))):
            piece = Cut.__new__(Cut)
            piece.name, piece.runs, piece.uv, piece.tri = f"{cut.name} {tag}", cut.runs, cut.uv, cut.tri
            piece.make(xyz * (m, 1, 1), (0.25 + 0.5 * k, m * sign),
                       flip=(m < 0) != (sign < 0), pressed=folded(cut, sign) * (m, 1, 1))
            legs_[cut.name, tag] = piece
            pieces.append(piece)
    # The waistband: a straight strip of two lengths, joined at the centre back and, under the lap, by the fly.
    order = [("Back", "in"), ("Back", "out"), ("Hip", ""), ("Front", ""), ("Front", ""), ("Hip", ""), ("Back", "out"), ("Back", "in")]
    parts = {"Front": (f, front), "Hip": (c, {"waist": front["hip waist"]}), "Back": (b, back)}
    runs = [len(parts[name][0].runs[f"waist {end}".strip()]) - 1 for name, end in order]
    spans = [_length(parts[name][1][f"waist {end}".strip()]) for name, end in order]
    marks = np.cumsum([0.0] + spans) - sum(spans) / 2
    lap = max(1, round(0.032 / spans[4] * runs[4]))              # cells of the left front the right length reaches over
    joint = lap * spans[4] / runs[4]
    up = max(2, round(BAND / fine))
    half = _ring(band_reach, 0.0, -1.0, 1.0, marks[-1] + 0.002, True)
    way = _length(half)
    bands = {}
    named = [(f"{name} {end}".strip(), marks[k], marks[k + 1], runs[k]) for k, (name, end) in enumerate(order)]
    right = [(f"{k} R", *rest) for k, *rest in named[:4]] + [("Front L", 0.0, joint, lap)]
    left = [("Front L", joint, marks[5], runs[4] - lap)] + [(f"{k} L", *rest) for k, *rest in named[5:]]
    for tag, feet, table in (("R", right, 1.0), ("L", left, 2.2)):
        lo, hi = feet[0][1], feet[-1][2]
        band = Cut(f"Waistband {tag}", [("foot " + k, _bezier((a, 0), (c, 0)), m) for k, a, c, m in feet]
                   + [("right end", _bezier((hi, 0), (hi, BAND)), up), ("top", _bezier((hi, BAND), (lo, BAND)), sum(m for *_, m in feet)),
                      ("left end", _bezier((lo, BAND), (lo, 0)), up)], fine)
        u, v = band.uv.T
        u = u + (-0.0023 if tag == "R" else 0.0023) * np.maximum(1.0 - np.abs(u - joint) / 0.05, 0.0)   # room for the needle
        where = _at(half, np.abs(u) / marks[-1] * (way - MIDDLE))
        where = np.c_[where[:, 0] * np.where(u < 0, -1, 1), where[:, 1], seam_z + 0.004 + v]
        band.make(where, (table, 2.2))
        bands[tag] = band
        pieces.append(band)
    for group, fabric in ((wool, WOOL), (firm, INTERFACED)):
        p = group.param
        p.use_group_bounding_box_diagonal = False
        p.contact_gap = 0.002
        p.shell_density, p.shell_young_modulus, p.shell_poisson_ratio = fabric["density"], fabric["young"], 0.4
        p.bend, p.friction = fabric["bend"], fabric["friction"]
        p.enable_strain_limit, p.strain_limit_percent = True, fabric["strain"]
    wool.param.bend_rest_angle_source = "FROM_REFERENCE"
    firm.param.bend_rest_angle_source = "FROM_GEOMETRY"
    for piece in pieces:
        group = firm if piece in bands.values() else wool
        group.add(piece.obj.name)
        solver.set_rest_shape_source(group_uuid=group.uuid, object_name=piece.obj.name, source="UV_PATTERN",
                                     pattern_uv_map="Pattern", pattern_scale=1.0)
        if group is wool:
            solver.set_bend_reference_shape_key(group_uuid=wool.uuid, object_name=piece.obj.name, shape_key_name="Pressed")
            stiff = piece.obj.vertex_groups.new(name="Pressed")
            u, v = piece.uv.T
            amount = np.maximum(np.where(np.abs(u) < 1e-6, 1.0, 0.0) * _pressed(piece.name, v, top),
                                0.6 * (1.0 - _smooth((v - foot - 0.030) / 0.02)))              # the hem, turned up inside
            for i, w in enumerate(amount):
                stiff.add([i], float(w), "REPLACE")
    solver.add_material_map(group_uuid=wool.uuid, parameter="bend", source_type="VERTEX_GROUP", source_name="Pressed",
                            target_value=WOOL["crease"])
    solver.param.frame_count = frame_count
    solver.param.gravity = (0, 0, -1.0)
    solver.param.dyn("gravity").time(20).hold().time(40).change((0, 0, -9.8))
    # ----- sew
    seams, sewn = [], []

    def sew(a, run_a, b_, run_b, name):
        one, two = (piece.runs[run] if isinstance(run, str) else run for piece, run in ((a, run_a), (b_, run_b)))
        sewn.append((a, one, b_, two))
        seams.append(solver.sew_seam(a.obj.name, ", ".join(map(str, one)), b_.obj.name, ", ".join(map(str, two)), name=name))

    sew(legs_["Front", "R"], "rise", legs_["Front", "L"], "rise", "Fly and front rise")
    sew(legs_["Back", "R"], "rise", legs_["Back", "L"], "rise", "Seat")
    for tag, word in (("R", "right"), ("L", "left")):
        sew(legs_["Front", tag], "inseam", legs_["Back", tag], "inseam", f"Inseam {word}")
        sew(legs_["Front", tag], "side", legs_["Back", tag], "side", f"Side seam {word}")
        sew(legs_["Hip", tag], "side", legs_["Back", tag], "hip side", f"Side seam over the hip {word}")
        sew(legs_["Front", tag], legs_["Front", tag].runs["corner"][:-1] + legs_["Front", tag].runs["mouth"], legs_["Hip", tag],
            legs_["Hip", tag].runs["mouth"] + legs_["Hip", tag].runs["corner"][1:], f"Pocket mouth {word}")
        sew(legs_["Hip", tag], "waist", bands[tag], f"foot Hip {tag}", f"Waist hip {word}")
        waist_run = legs_["Front", tag].runs["waist"]            # from the side to the centre
        if tag == "L":
            sew(legs_["Front", "L"], waist_run[-lap - 1:], bands["R"], "foot Front L", "Waist front under the lap")
            waist_run = waist_run[:-lap]
        sew(legs_["Front", tag], waist_run, bands[tag], f"foot Front {tag}", f"Waist front {word}")
        for end in ("in", "out"):
            sew(legs_["Back", tag], f"waist {end}", bands[tag], f"foot Back {end} {tag}", f"Waist back {word}, {end}side the dart")
        sew(legs_["Back", tag], "dart in", legs_["Back", tag], "dart out", f"Back dart {word}")
    sew(bands["L"], "right end", bands["R"], "left end", "Band centre back")
    sew(bands["L"], "left end", bands["R"], "right end", "Band front")
    state = _addon_module("models.groups").get_addon_data(bpy.context.scene).state
    for pair in state.merge_pairs:
        pair.weld, pair.stitch_stiffness = True, 4.0
    state.post_snap_exactly = False                              # the pieces stay as solved
    # A dart closes to a point, so its two edges share the last vertex and start without a gap there.
    bad = [(s["pair"], s["gap_status"], s["gap"]) for s in seams if s["gap_status"] != "ok" and s["pair"][0] != s["pair"][1]]
    print(f"tailor-trousers: {len(pieces)} pieces, {sum(len(p.uv) for p in pieces)} vertices, {len(seams)} seams", *bad)
    _finish(pieces, sewn, legs_, bands, front, back, top)
    studio(body.height, detail=(0.0, -0.12, 1.02))
    # The figure stands still while the garment settles, then shifts its weight to one leg and lets its arms sink.
    body.pose(begin=40, frames=50)
    solver.recapture_all_deformations(wait=True)
    return [p.obj for p in pieces]


if __name__ == "__main__":
    build()
