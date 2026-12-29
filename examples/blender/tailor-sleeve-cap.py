# File: tailor-sleeve-cap.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Launch inside Blender (Scripting workspace, or
# `blender --python examples/blender/tailor-sleeve-cap.py`) to sew a
# sleeve cap into an armhole.
#
# Both edges are the same curve and the sleeve lies 5 cm in front of the
# bodice, but the sleeve cap is 12 percent longer and has more vertices than
# the armhole. A tailor marks the two pieces with NOTCHES and matches the
# marks first; here two notches pin the third and two thirds of the cap to the
# same points of the armhole. Between the marks the ease is gathered toward the
# middle of each stretch ("middle"), as a tailor eases the top of a cap. The
# pinstriped sleeve and the linen bodice hang from a rail.
#
# Transfer and Run as usual. The notches show in the Tailor panel and move
# with the seam. The scene keeps a small photographer's studio: lights, a floor
# and a camera.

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


# ---------------------------------------------------------------------------
# Fabrics: the values of the bundled material presets (presets/materials.toml)
# that suit a garment: (Young modulus, bend, friction, Poisson ratio, strain limit in percent).
# ---------------------------------------------------------------------------
FABRICS = {
    "silk": (500.0, 1.42, 0.25, 0.40, 6.0),
    "cotton": (5500.0, 4.3, 0.35, 0.35, 5.0),
    "wool": (2000.0, 3.67, 0.40, 0.40, 8.0),
    "denim": (10000.0, 10.0, 0.50, 0.25, 3.0),
}


def _fabric(group, kind):
    """Set the parameters of a SHELL group to those of the fabric *kind*."""
    young, bend, friction, poisson, strain = FABRICS[kind]
    p = group.param
    p.shell_density = 1.0
    p.shell_young_modulus = young
    p.shell_poisson_ratio = poisson
    p.bend = bend
    p.friction = friction
    p.enable_strain_limit = True
    p.strain_limit_percent = strain


STUDIO = ("Studio Floor", "Studio Key", "Studio Fill", "Studio Rim", "Studio Camera")


def _remove_example_data() -> None:
    """Delete what an earlier run made, by its own names, in every scene."""
    for name in NAMES + ("Form",) + STUDIO:
        obj = bpy.data.objects.get(name)
        if obj is not None:
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if data is not None and data.users == 0:
                kind = {"MESH": bpy.data.meshes, "LIGHT": bpy.data.lights, "CAMERA": bpy.data.cameras}
                for coll in kind.values():
                    if data.name in coll and coll[data.name] == data:
                        coll.remove(data)         # the struct is gone now: touch it no more
                        break
        for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras):
            if name in coll and coll[name].users == 0:
                coll.remove(coll[name])


def _material(name, rgb, pattern="plain", rough=0.78, sheen=0.5, stripe=None, weave=1.0):
    """A woven-cloth material: sheen, a fine weave in the bump, and an optional pinstripe
    (``stripe`` = (spacing in metres, stripe rgb)). It reads the UV map, which is in metres."""
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1.0)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        return mat
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    for key, value in (("Sheen Weight", sheen), ("Sheen Roughness", 0.45), ("Sheen Tint", (*[min(1.0, c + 0.25) for c in rgb], 1.0))):
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = value
    uv = nt.nodes.new("ShaderNodeTexCoord")
    if weave > 0.0:
        chk = nt.nodes.new("ShaderNodeTexChecker")
        chk.inputs["Scale"].default_value = 900.0
        nt.links.new(uv.outputs["UV"], chk.inputs["Vector"])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.18 * weave
        bump.inputs["Distance"].default_value = 0.0006
        nt.links.new(chk.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    if stripe is not None:
        spacing, srgb = stripe
        stripes_node = nt.nodes.new(type="ShaderNodeTexWave")
        stripes_node.wave_type, stripes_node.bands_direction = "BANDS", "X"
        stripes_node.inputs["Scale"].default_value = math.pi / (10.0 * spacing)     # the texture has 10 bands per pi
        stripes_node.inputs["Distortion"].default_value = 0.0
        nt.links.new(uv.outputs["UV"], stripes_node.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.90
        ramp.color_ramp.elements[1].position = 0.98
        ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(stripes_node.outputs["Fac"], ramp.inputs["Fac"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["A"].default_value = (*rgb, 1.0)
        mix.inputs["B"].default_value = (*srgb, 1.0)
        nt.links.new(ramp.outputs["Color"], mix.inputs["Factor"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    return mat


def _object(name, verts, faces, rgb, uv=None, **material):
    """A mesh object in the active scene, smooth shaded, with a cloth material of colour *rgb*
    and the UV map *uv* (one (u, v) in metres per vertex) when given."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(float(c) for c in v) for v in verts], [], faces)
    mesh.update()
    if uv is not None:
        layer = mesh.uv_layers.new(name="UVMap")
        index = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", index)
        layer.data.foreach_set("uv", np.asarray(uv, dtype=np.float32)[index].ravel())
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.materials.append(_material(name, rgb, **material))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _pin_vertices(obj, name, indices):
    """Pin the vertices ``indices`` of a mesh through a vertex group."""
    obj.vertex_groups.new(name=name).add(list(indices), 1.0, "REPLACE")


def _text(numbers):
    """Vertex numbers as the text ``sew_seam`` reads, such as "0, 7, 14"."""
    return ", ".join(str(v) for v in numbers)


def _grid_faces(columns, rows):
    """Quads of a grid whose vertex ``j * columns + i`` is column i, row j."""
    return [(j * columns + i, j * columns + i + 1, (j + 1) * columns + i + 1, (j + 1) * columns + i)
            for j in range(rows - 1) for i in range(columns - 1)]


def _lerp(a, b, t):
    return a + (b - a) * t


def _smooth(t):
    """0 to 1 with zero slope at both ends."""
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


class _Seams:
    """Sews the seams of a garment by name, and checks them at the end."""

    def __init__(self, solver):
        self.solver, self.made = solver, []

    def sew(self, name, a, run_a, b, run_b, **options):
        seam = self.solver.sew_seam(a.name, _text(run_a), b.name, _text(run_b), name=name, **options)
        self.made.append((name, seam))
        return seam

    def verify(self, label, expected):
        """Every seam made, none starting too close for the solver."""
        if len(self.made) != expected:
            raise RuntimeError(f"{label}: {len(self.made)} seams made, {expected} expected")
        close = [n for n, s in self.made if s.get("gap_status") == "too_close"]
        if close:
            raise RuntimeError(f"{label}: seams start too close for the solver: {close}")
        worst = max(self.made, key=lambda m: abs(m[1]["ease_percent"]))
        print(f"{label}: {len(self.made)} seams, {sum(s['ties'] for _, s in self.made)} ties, "
              f"most ease {worst[1]['ease_percent']:.1f} percent ({worst[0]})")


def _aim(obj, target):
    """Turn *obj* so that its -Z axis looks at *target* with +Y up."""
    from mathutils import Vector
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _studio(target_z=0.92, azimuth=-24.0, elevation=7.0, distance=4.6, lens=85.0, floor=(0.55, 0.55, 0.57)):
    """A photographer's set: a grey floor and backdrop, a soft key, fill and rim light, a camera
    in front and a little to the side, and the viewport in material view through that camera."""
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = 1080, 1350
    scene.view_settings.view_transform = "Standard"  # neutral colours
    world = scene.world or bpy.data.worlds.new("World")
    world.use_nodes = True
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.35, 0.36, 0.39, 1.0)
        bg.inputs["Strength"].default_value = 0.45
    # The floor is a cyclorama: it sweeps up into the backdrop behind the form, so no horizon shows.
    profile = [(-9.0, 0.0), (1.0, 0.0)]
    radius = 2.2
    profile += [(1.0 + radius * math.sin(t * math.pi / 2 / 8), radius - radius * math.cos(t * math.pi / 2 / 8)) for t in range(1, 9)]
    profile += [(1.0 + radius, 7.0)]
    verts, faces = [], []
    for x in (-12.0, 12.0):
        for y, z in profile:
            verts.append((x, y, z - 0.001))
    m = len(profile)
    faces = [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)]
    _object("Studio Floor", verts, faces, floor, rough=0.9, sheen=0.0, weave=0.0)
    target = (0.0, 0.0, target_z)
    for name, location, energy, size, color in (
            ("Studio Key", (-3.4, -3.8, 3.4), 260.0, 2.6, (1.0, 0.95, 0.88)),
            ("Studio Fill", (3.8, -2.6, 1.8), 75.0, 3.2, (0.88, 0.93, 1.0)),
            ("Studio Rim", (1.8, 3.6, 3.0), 160.0, 1.6, (1.0, 1.0, 1.0))):
        data = bpy.data.lights.new(name, "AREA")
        data.energy, data.size, data.color = energy, size, color
        light = bpy.data.objects.new(name, data)
        light.location = location
        bpy.context.scene.collection.objects.link(light)
        _aim(light, target)
    cam_data = bpy.data.cameras.new("Studio Camera")
    cam_data.lens = lens
    view_cam = bpy.data.objects.new("Studio Camera", cam_data)
    a, e = math.radians(azimuth), math.radians(elevation)
    view_cam.location = (target[0] + distance * math.cos(e) * math.sin(a), target[1] - distance * math.cos(e) * math.cos(a),
                    target[2] + distance * math.sin(e))
    scene.collection.objects.link(view_cam)
    _aim(view_cam, target)
    scene.camera = view_cam
    wm = bpy.context.window_manager
    for window in (wm.windows if wm is not None else ()):
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.type = "MATERIAL"
                space.region_3d.view_perspective = "CAMERA"


NAMES = ("Bodice", "Sleeve", "Hanger Rail")


def _rail(name, x0, x1, z, radius=0.012, rgb=(0.20, 0.09, 0.035)):
    """A wooden bar along X, for the panels to hang from."""
    segs = 20
    verts = [(x, radius * math.cos(2.0 * math.pi * k / segs), z + radius * math.sin(2.0 * math.pi * k / segs))
             for x in (x0, x1) for k in range(segs)]
    faces = [(k, (k + 1) % segs, segs + (k + 1) % segs, segs + k) for k in range(segs)]
    return _object(name, verts, faces, rgb, rough=0.45, sheen=0.0, weave=0.0)


# The most a panel field or an MCP call may ask of a size-driving parameter:
# {name: (lowest, highest)}. A value outside is refused before anything is built.
# Default n (48) is what the Examples panel populates; the GitHub Actions rig builds a small n
# from ARGS in scenarios/bl_blender_examples.py and the small dict of bl_mcp_examples_bounded.py.
LIMITS = {"n": (3, 80)}


def check(n: int, ease: float, **_):
    """Refuse, before anything is cleared, an ease that leaves a side with no length."""
    if not -50.0 < ease < 100.0:
        raise ValueError(f"ease must be between -50 and 100 percent, got {ease!r}")


def build(n: int = 48, ease: float = 12.0, width: float = 0.5, height: float = 0.8,
          depth: float = 0.15, frame_count: int = 80):
    """Sleeve cap with notches.

    A curved armhole sewn to a longer sleeve cap by arc length, with two
    notches that tie matching marks of the two edges.
    """
    check(n, ease)
    solver = _resolve_solver()
    solver.clear()
    _remove_example_data()

    columns = n + 1
    rows_cap = n + 4          # the sleeve has more vertices on the seam than the bodice

    def panel(name, direction, rows, length, y, rgb, **material):
        # Column 0 is the seam, a half sine pushed into the bodice; the curve
        # fades out across the panel.
        verts = []
        for j in range(rows + 1):
            v = j / rows
            for i in range(columns):
                u = i / n
                x = direction * width * u + depth * math.sin(math.pi * v) * (1.0 - u)
                verts.append((x, y, 1.5 - length * (1.0 - v)))
        uv = [(p[0], p[2]) for p in verts]
        return _object(name, verts, _grid_faces(columns, rows + 1), rgb, uv=uv, **material)

    bodice = panel("Bodice", 1.0, n, height, 0.0, (0.52, 0.47, 0.38), rough=0.85, sheen=0.6)
    sleeve = panel("Sleeve", -1.0, rows_cap, height * (1.0 + ease / 100.0), 0.05, (0.050, 0.075, 0.160),
                   stripe=(0.030, (0.60, 0.62, 0.72)), rough=0.7, sheen=0.5)
    _rail("Hanger Rail", -0.58, 0.58, 1.519)
    group = solver.create_group("Cloth", "SHELL")
    group.param.use_group_bounding_box_diagonal = False
    group.param.contact_gap = 0.002
    _fabric(group, "cotton")
    for obj, rows in ((bodice, n), (sleeve, rows_cap)):
        group.add(obj.name)
        _pin_vertices(obj, "Outer", [j * columns + n for j in range(rows + 1)])
        group.create_pin(obj.name, "Outer")
    solver.param.frame_count = frame_count
    _studio(target_z=1.14, distance=3.3, azimuth=-14.0, elevation=4.0, lens=70.0)

    marks = [(round(rows_cap * f), round(n * f)) for f in (1.0 / 3.0, 2.0 / 3.0)]
    seam = solver.sew_seam(sleeve.name, _text(j * columns for j in range(rows_cap + 1)),
                           bodice.name, _text(j * columns for j in range(n + 1)),
                           name="Cap", ease="middle", notches=", ".join(f"{i}:{j}" for i, j in marks))
    print(f"tailor-sleeve-cap: {seam['ties']} ties, ease {seam['ease_percent']:.1f} percent,"
          f" notches {marks}")
    return [bodice, sleeve]


if __name__ == "__main__":
    build()
