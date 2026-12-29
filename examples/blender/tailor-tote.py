# File: tailor-tote.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Launch inside Blender (Scripting workspace, or
# `blender --python examples/blender/tailor-tote.py`) to sew a leather tote bag.
#
# A soft tote of cognac leather on a plinth. Front, back, two side gussets, the base and two handles are cut flat; the
# flat cut is the rest shape of the leather. The gussets have a pressed fold down their middle, and the base is leather
# on a stiffener. Nothing is pinned: the bag stands on its base and slumps over the book and the pouch inside it.
# The seams:
#   Corner seam (four)     front, gusset, back and gusset to each other, all the way round
#   Base seam (four)       the foot of each of them to the base
#   Handle front, back     both ends of each handle to its panel, each sewn on round a box
# Transfer and Run as usual; the seams are listed under Tailor. The pieces that are simulated lie inside the finished
# garment, which follows them: a click on it selects a piece.

import math

import bpy
import numpy as np

EXAMPLE = "tailor-tote"
# Stiffness against bending, derived: the add-on's Leather preset (1.8 at 1 kg/m2) is fitted to garment leather of 0.64 to
# 0.96 mm. Stiffness grows with the cube of a bonded thickness; a loose lining adds its own. Taken as 0.85 kg/m2 per mm.
LEATHER = dict(density=1.25, young=13000.0, bend=4.7, friction=0.45, strain=3.0)      # soft grain leather 1.3 mm, cotton lining
SEAM, TURNED = 34.0, 49.0                      # its bend where the allowance is glued back, 2.6 mm; at the turned and faced top, 2.95 mm
BOARD = dict(density=2.6, young=13000.0, bend=40.0, friction=0.45, strain=3.0)        # the base: leather on a stiffener
STRAPS = dict(density=2.2, young=13000.0, bend=19.0, friction=0.45, strain=3.0)       # two layers of leather glued on each other, 2.6 mm
ALLOWANCE = 0.009                              # turned back at either side of a corner seam
# The size n is the number of rows of cells from the base to the top edge.
LIMITS = {"n": (16, 90)}
# The bag, in metres, seams not counted.
BASE = (0.150, 0.060)                          # half the length of the base, half its depth: half as wide are the panels and the gussets
TOP = (0.158, 0.050)                           # the same at the top edge: the gussets narrow a little
HIGH = 0.300                                   # from the base to the top edge
HANDLE = (0.022, 0.580, 0.080, 0.085)          # width, free length, half the distance between its ends, length sewn on
BOOK = (0.230, 0.024, 0.190)                   # in the bag: a big book, leaning on the front, its length, thickness and height
POUCH = (0.060, 0.026, 0.045)                  # and a soft pouch, half its length, depth and height
PLINTH = (0.62, 0.42, 0.40)                    # length, depth, height of what it stands on
TILT = (0.46, 0.29)                            # how far the front and the back handle lean at the start, away from the bag, in radians
FOLD = 50.0                                    # the crease down the middle of a gusset, in degrees, pressed inwards
NEEDLE = 0.0040                                # the two edges of a seam start this far apart
LAY = 0.0040                                   # and the ends of the handles this far off the panel


def check(n: int, **_):
    """Refuse, before anything is cleared, a size the pieces cannot be cut at."""
    if not LIMITS["n"][0] <= n <= LIMITS["n"][1]:
        raise ValueError(f"n must be {LIMITS['n'][0]} to {LIMITS['n'][1]}, got {n!r}")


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


def _unit_rows(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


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
    number of cells: the two edges of a seam get the same number, so they are sewn vertex to vertex. *lines* are
    chalked on the piece, (name, points): the mesh has its edges along them, where a pocket is sewn on."""

    def __init__(self, name, outline, h, lines=()):
        from mathutils.geometry import delaunay_2d_cdt
        self.name, self.runs, ring = name, {}, []
        for key, curve, cells in outline:
            start = len(ring)
            ring += list(_at(curve, np.linspace(0.0, _length(curve), cells + 1))[:-1])
            self.runs[key] = list(range(start, start + cells + 1))
        n = len(ring)
        ring = np.array(ring)
        for run in self.runs.values():
            run[-1] %= n
        fixed, tied = list(ring), [(i, (i + 1) % n) for i in range(n)]
        for key, points in lines:
            run = list(range(len(fixed), len(fixed) + len(points)))
            fixed += [np.asarray(p, float) for p in points]
            self.runs[key] = run
            tied += list(zip(run[:-1], run[1:]))
        fixed, ends = np.array(fixed), np.array(tied)
        lo, hi = ring.min(axis=0), ring.max(axis=0)
        rise = h * math.sqrt(3) / 2
        across, up = int((hi[0] - lo[0]) / h / 2) + 2, int((hi[1] - lo[1]) / rise) + 1
        fill = np.array([((lo[0] + hi[0]) / 2 + (i + 0.5 * (j % 2)) * h, lo[1] + j * rise)
                         for j in range(up + 1) for i in range(-across, across + 1)])
        fill = fill[_inside(fill, ring)]
        fill = fill[_to_segments(fill, fixed[ends[:, 0]], fixed[ends[:, 1]]) > 0.55 * h]
        pts = np.vstack([fixed, fill])
        for turn in range(8):                                   # triangulate, then even the points out, eight times
            out = delaunay_2d_cdt([tuple(p) for p in pts], tied, [], 1, 1e-7)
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

    def make(self, xyz, table):
        """The Blender object at its starting pose, with the flat piece as its UV map, laid at *table* so that no two
        pieces overlap there."""
        self.xyz, self.table = np.asarray(xyz, float), np.asarray(table, float)
        mesh = bpy.data.meshes.new(self.name)
        mesh.from_pydata([tuple(map(float, p)) for p in self.xyz], [], [tuple(map(int, t)) for t in self.tri])
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        corner = np.empty(len(mesh.loops), int)
        mesh.loops.foreach_get("vertex_index", corner)
        mesh.uv_layers.new(name="Pattern").uv.foreach_set("vector", (self.uv + self.table)[corner].astype("f4").ravel())
        self.obj = _new_object(self.name, mesh)
        return self


class Tape(Cut):
    """A strip cut along the grain, u along it and v across: *along* and *across* are where its rows of cells end."""

    def __init__(self, name, along, across):
        self.name, n, m = name, len(along), len(across)
        self.along, self.across = np.asarray(along, float), np.asarray(across, float)
        self.uv = np.stack(np.meshgrid(self.along, self.across, indexing="ij"), axis=2).reshape(-1, 2)
        grid = self.grid = np.arange(n * m).reshape(n, m)
        a, b, c, d = grid[:-1, :-1].ravel(), grid[1:, :-1].ravel(), grid[1:, 1:].ravel(), grid[:-1, 1:].ravel()
        odd = np.add.outer(np.arange(n - 1), np.arange(m - 1)).ravel() % 2 == 1
        self.tri = np.vstack([np.where(odd[:, None], np.c_[a, b, c], np.c_[a, b, d]), np.where(odd[:, None], np.c_[a, c, d], np.c_[b, c, d])])
        if self.along[-1] < self.along[0]:                      # drawn towards -u: the other face is up
            self.tri = self.tri[:, ::-1]
        self.runs = {"start": grid[0].tolist(), "end": grid[-1].tolist(), "low": grid[:, 0].tolist(), "high": grid[:, -1].tolist(),
                     "middle": grid[:, m // 2].tolist()}


def _new_object(name, mesh):
    obj = bpy.data.objects.new(name, mesh)
    obj["ppf_example"] = EXAMPLE
    bpy.context.scene.collection.objects.link(obj)
    return obj


# ----- the pattern ----------------------------------------------------------------------------------------------

def _panel(h, side):
    """The front and back (*side* 0) or a gusset (1): the origin is the middle of its lower edge. Chalked on the front and
    back are the boxes the handles are sewn to, all the way round, and on a gusset the line it folds at."""
    low, top = BASE[side], TOP[side]
    around, rows = 2 * round(low / h), round(HIGH / h)
    outline = [("base", _bezier((-low, 0.0), (low, 0.0)), around), ("right", _bezier((low, 0.0), (top, HIGH)), rows),
               ("top", _bezier((top, HIGH), (-top, HIGH)), around), ("left", _bezier((-top, HIGH), (-low, 0.0)), rows)]
    boxes = [("fold", np.c_[np.zeros(rows - 1), np.linspace(0.0, HIGH, rows + 1)[1:-1]])] if side == 1 else []
    for tag, x in (("L", -HANDLE[2]), ("R", HANDLE[2])) if side == 0 else ():
        along, across = _strap_cells(h)
        w, foot, head = 0.5 * HANDLE[0], HIGH - HANDLE[3], HIGH - 0.012
        down = np.linspace(head, foot, along + 1)
        over = np.linspace(-w, w, across + 1)
        boxes.append((f"handle {tag}", np.vstack([np.c_[np.full(along + 1, x - w), down], np.c_[x + over[1:-1], np.full(across - 1, foot)],
                                                  np.c_[np.full(along + 1, x + w), down[::-1]], np.c_[x + over[-2:0:-1], np.full(across - 1, head)]])))
    return outline, boxes


def _bottom(h):
    """The base: a rectangle, its edges named after what is sewn to them."""
    a, b = BASE
    long, short = 2 * round(a / h), 2 * round(b / h)
    return [("front", _bezier((a, b), (-a, b)), long), ("left", _bezier((-a, b), (-a, -b)), short),
            ("back", _bezier((-a, -b), (a, -b)), long), ("right", _bezier((a, -b), (a, b)), short)]


def _half_width(side, v):
    return BASE[side] + (TOP[side] - BASE[side]) * v / HIGH


def _strap_cells(h):
    """Cells of a handle: along the part that is sewn on, and across."""
    return max(6, round((HANDLE[3] - 0.012) / min(h, 0.0085))), max(3, round(HANDLE[0] / min(h, 0.0060)))


def _strap(h):
    """A handle: one straight strip, u along it from its middle."""
    sewn, across = _strap_cells(h)
    half = 0.5 * HANDLE[1] + 0.012
    free = 2 * round(half / min(h, 0.0085))
    end = half + HANDLE[3] - 0.012
    along = np.r_[np.linspace(-end, -half, sewn + 1)[:-1], np.linspace(-half, half, free + 1), np.linspace(half, end, sewn + 1)[1:]]
    return along, np.linspace(-0.5 * HANDLE[0], 0.5 * HANDLE[0], across + 1), sewn


# ----- what is sewn on last -------------------------------------------------------------------------------------
#
# Stitches and rivets are drawn on the pattern and fastened to the leather: they lie on it at every frame.

THICK = 0.0016                                                  # leather and lining, as they are drawn
STITCH = dict(length=0.0042, gap=0.0011, thread=0.0006)         # heavy thread, about five to the inch


def _rivet(r=0.0045, high=0.0020):
    """The cap of a rivet: a low dome with a rounded rim, its back at z = 0."""
    rings, sides = [(1.0, 0.0), (1.0, 0.35), (0.93, 0.62), (0.75, 0.84), (0.45, 0.97)], 32
    verts = [(r * a * math.cos(2 * math.pi * k / sides), r * a * math.sin(2 * math.pi * k / sides), high * z) for a, z in rings for k in range(sides)]
    faces = [(i * sides + k, i * sides + (k + 1) % sides, (i + 1) * sides + (k + 1) % sides, (i + 1) * sides + k)
             for i in range(len(rings) - 1) for k in range(sides)]
    mesh = bpy.data.meshes.new("Tote rivet")
    mesh.from_pydata(verts + [(0.0, 0.0, high)], [], faces + [((len(rings) - 1) * sides + k, (len(rings) - 1) * sides + (k + 1) % sides, len(verts)) for k in range(sides)])
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    return mesh


def _plain(name, colour, rough):
    s = _Shader(name, colour)
    s.surface(Base_Color=colour, Roughness=rough, Specular_IOR_Level=0.3)
    return s.material


def _finish(solver, pieces, others):
    """Join the pieces for the eye, turn the edges and lay on stitches and rivets. *others*: the plinth, the book and the pouch."""
    hide = fabric("Tote leather", "bag leather", "cognac", uv="Pattern")
    lining = fabric("Tote lining", "twill", "ecru", uv="Pattern")
    thread, brass = trimming("Tote thread", "thread", "beech"), trimming("Tote brass", "metal", "brass")
    board, paper, cloth = _plain("Tote plinth", (0.15, 0.15, 0.15), 0.8), _plain("Tote book", (0.030, 0.050, 0.060), 0.6), fabric("Tote pouch", "flannel", "grey")
    paint = trimming("Tote edge", "edge paint", (0.095, 0.032, 0.011))                 # about half as light as the leather: a line of its own
    for material in (hide, lining, thread, brass, paint, board, paper, cloth):
        material["ppf_example"] = EXAMPLE
    for obj, material in zip(others, (board, paper, cloth)):
        obj.data.materials.append(material)
    for piece in pieces.values():
        piece.obj.data.materials.append(hide)
    for name in PANELS:                                         # inside, a strip of leather faces the top edge
        piece = pieces[name]
        near = np.clip((piece.uv[:, 1] - (HIGH - 0.040)) / 0.010 + 0.5, 0.0, 1.0)
        group = piece.obj.vertex_groups.new(name="Facing")
        for k in np.flatnonzero(near):
            group.add([int(k)], float(near[k]), "REPLACE")
    for name in ("Handle front", "Handle back"):
        piece = pieces[name]
        free = np.flatnonzero(np.abs(piece.uv[:, 0]) < 0.5 * HANDLE[1] + 0.045)         # the far part of its sewn ends shows no inside
        piece.obj.vertex_groups.new(name="Facing").add([int(k) for k in free], 1.0, "REPLACE")
    solver.add_finished_view([p.obj.name for p in pieces.values()], thickness=THICK, smoothness=2, lining=lining.name, facing="Facing",
                             edge=paint.name, plies={pieces[name].obj.name: 2.6 / 1.6 for name in ("Handle front", "Handle back")})

    def mine(made):
        """Mark a row of thread as part of this example, so that the next run clears it."""
        bpy.data.objects[made["object"]]["ppf_example"] = EXAMPLE
    for name, (side, _) in PANELS.items():
        piece = pieces[name]
        solver.turn_edge(piece.obj.name, piece.runs["top"], width=0.030, layers=2.0)
        for k, offset in enumerate((0.0035, 0.0270)):
            mine(solver.topstitch(piece.obj.name, piece.runs["top"], offset=offset, name=f"{name} top row {k + 1}", material=thread.name, **STITCH))
        mine(solver.topstitch(piece.obj.name, piece.runs["base"], offset=0.0030, name=f"{name} base row", material=thread.name, **STITCH))
        for tag, sign in (("left", -1.0), ("right", 1.0)):      # beside the corner seam, down to the row along the base
            path = [(sign * (_half_width(side, v) - 0.0030), v) for v in (0.0045, HIGH - 0.0010)]
            mine(solver.topstitch(piece.obj.name, path=[tuple(np.array(q) + piece.table) for q in path], name=f"{name} {tag} row", material=thread.name, **STITCH))
    for name in ("Handle front", "Handle back"):
        piece = pieces[name]
        w, end, box = 0.5 * HANDLE[0] - 0.0028, 0.5 * HANDLE[1] + HANDLE[3], HANDLE[3] - 0.012
        loop = [(-end + 0.0030, -w), (end - 0.0030, -w), (end - 0.0030, w), (-end + 0.0030, w), (-end + 0.0030, -w)]
        mine(solver.topstitch(piece.obj.name, path=[tuple(np.array(p) + piece.table) for p in loop], name=f"{name} row", material=thread.name, **STITCH))
        reach = 0.5 * HANDLE[1] - 0.004                         # the same thread comes out on the inside, where the strap is free
        for tag, v in (("low", -w), ("high", w)):
            mine(solver.topstitch(piece.obj.name, path=[tuple(np.array(p) + piece.table) for p in ((-reach, v), (reach, v))], name=f"{name} inner row {tag}", material=thread.name, inside=True, **STITCH))
        for tag, sign in (("L", -1.0), ("R", 1.0)):
            across = [(sign * (end - box), -w), (sign * (end - box), w)]
            mine(solver.topstitch(piece.obj.name, path=[tuple(np.array(p) + piece.table) for p in across], name=f"{name} cross row {tag}", material=thread.name, **STITCH))
            cap = _new_object(f"{name} rivet {tag}", _rivet())
            cap.data.materials.append(brass)
            solver.fasten(cap.name, piece.obj.name, at=tuple(np.array((sign * (end - box + 0.012), 0.0)) + piece.table))


# ----- the bag --------------------------------------------------------------------------------------------------

PANELS = {"Front": (0, 0), "Gusset right": (1, 1), "Back": (0, 2), "Gusset left": (1, 3)}       # which cut, and its quarter turn round the bag


def _stand(name, uv, out=0.0):
    """Where points of a panel stand at the start: the bag is open and upright, every seam a little apart. *out* is how far
    off the panel."""
    side, turn = PANELS[name]
    u, v = np.asarray(uv, float).reshape(-1, 2).T
    slope = (TOP[1 - side] - BASE[1 - side]) / HIGH              # a panel leans by what its neighbours widen or narrow
    away = _half_width(1 - side, v) + NEEDLE / math.sqrt(2.0) + out
    c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[turn]
    return np.c_[c * u + s * away, s * u - c * away, PLINTH[2] + 0.0030 + NEEDLE + v * math.sqrt(1.0 - slope ** 2)]


def _handle(uv, tilt):
    """Where points of the front handle stand at the start: flat on the panel where it is sewn on, then up, leaning out by
    *tilt*, a quarter turn on the way, and over in an arch that bends the strap across its flat side. Nothing is stretched
    but the edges of the quarter turn, by less than 1 %."""
    u, v = np.asarray(uv, float).T
    r, lift = HANDLE[2], 0.5 * HANDLE[1] - 0.5 * math.pi * HANDLE[2]
    s, end = 0.5 * HANDLE[1] - np.abs(u), np.sign(u)            # the way up from the top edge, below 0 where it is sewn on
    turn = np.maximum(s - lift, 0.0) / r
    quarter = 0.5 * math.pi * _smooth((s - 0.040) / (lift - 0.040))
    # In the plane of the arch: across, up, and out of it.
    across = end * (r * np.cos(turn) + v * np.cos(quarter) * np.cos(turn))
    up = np.minimum(s, lift) + r * np.sin(turn) + v * np.cos(quarter) * np.sin(turn)
    off = v * np.sin(quarter)
    # The plane bends out over the first 4 cm, as a sheet of paper would, and goes on straight.
    bend = 0.040 / tilt
    a = tilt * np.clip(up / 0.040, 0.0, 1.0)
    rest = np.maximum(up - 0.040, 0.0)
    out, high = bend * (1.0 - np.cos(a)) + rest * np.sin(a), bend * np.sin(a) + rest * np.cos(a)
    on = _stand("Front", np.c_[across, HIGH + np.minimum(up, 0.0)], LAY)
    return on + np.c_[0.0 * u, off * np.cos(a) - out, off * np.sin(a) + np.where(up > 0.0, high, 0.0)]


def _plinth():
    x, y, z = 0.5 * PLINTH[0], 0.5 * PLINTH[1], PLINTH[2]
    verts = [(i * x, j * y, k * z) for k in (0, 1) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    faces = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    mesh = bpy.data.meshes.new("Tote plinth")
    mesh.from_pydata(verts, [], faces)
    return _new_object("Tote plinth", mesh)


def _book():
    """A bound book on its lower edge, its corners a little round. It leans on the front."""
    import bmesh
    b = bmesh.new()
    bmesh.ops.create_cube(b, size=1.0)
    for v in b.verts:
        v.co = (v.co.x * BOOK[0], v.co.y * BOOK[1], v.co.z * BOOK[2])
    bmesh.ops.bevel(b, geom=b.edges[:], offset=0.003, segments=2, affect="EDGES", profile=0.5)
    bmesh.ops.triangulate(b, faces=b.faces[:])
    c, s = math.cos(math.radians(5.0)), math.sin(math.radians(5.0))
    for v in b.verts:
        v.co = (v.co.x, c * v.co.y - s * v.co.z, s * v.co.y + c * v.co.z)
    b.verts.index_update()
    points, faces = [v.co[:] for v in b.verts], [[v.index for v in f.verts] for f in b.faces]
    b.free()
    # The bevel returns the same faces in another order each time; the example is the same at every build.
    faces = sorted(f[f.index(min(f)):] + f[:f.index(min(f))] for f in faces)
    mesh = bpy.data.meshes.new("Tote book")
    mesh.from_pydata(points, [], faces)
    return _new_object("Tote book", mesh)


def _pouch():
    """A soft pouch, a pillow with full corners."""
    import bmesh
    b = bmesh.new()
    bmesh.ops.create_icosphere(b, subdivisions=3, radius=1.0)
    for v in b.verts:
        v.co = [half * math.copysign(abs(c) ** 0.7, c) for half, c in zip(POUCH, v.co)]
    mesh = bpy.data.meshes.new("Tote pouch")
    b.to_mesh(mesh)
    b.free()
    return _new_object("Tote pouch", mesh)


def build(n: int = 32, frame_count: int = 160):
    """Soft leather tote on a plinth.

    A slouchy shopper of soft grain leather: front, back and two gussets joined by four corner seams, a base on a stiffener,
    two handles whose flat ends are sewn on in a box. A big book and a soft pouch are in it. It stands upright and open
    at the start and slumps; the gussets fold along their middle, the handles fall to the front and to the back. ``n`` is
    the number of rows of cells from the base to the top edge.
    """
    check(n)
    solver = _resolve_solver()
    solver.clear()
    _remove_example_data()
    h = HIGH / n
    floor = PLINTH[2] + 0.0030
    plinth = _plinth()
    # ----- cut
    pieces = {}
    for (name, (side, _)), table in zip(PANELS.items(), ((0.6, 0.6), (1.1, 0.6), (1.6, 0.6), (2.1, 0.6))):
        outline, boxes = _panel(h, side)
        cut = Cut(name, outline, h, boxes)
        pieces[name] = cut.make(_stand(name, cut.uv), table)
    cut = Cut("Base", _bottom(h), h)
    pieces["Base"] = cut.make(np.c_[cut.uv * (1.0, -1.0), np.full(len(cut.uv), floor)], (0.6, 0.2))
    along, across, sewn = _strap(h)
    for name, sign, tilt, table in (("Handle front", 1.0, TILT[0], (0.6, 1.1)), ("Handle back", -1.0, TILT[1], (1.6, 1.1))):
        cut = Tape(name, along, across)
        pieces[name] = cut.make(_handle(cut.uv, tilt) * (sign, sign, 1.0), table)
    book, pouch = _book(), _pouch()
    book.location = (0.024, -0.030, floor + 0.006 + 0.5 * BOOK[2])
    pouch.location = (-0.060, 0.028, floor + 0.005 + POUCH[2])
    bpy.context.view_layer.update()
    # ----- the leather
    ground = solver.create_group("Plinth", "STATIC")
    ground.add(plinth.name)
    ground.param.use_group_bounding_box_diagonal = False
    ground.param.contact_gap, ground.param.friction = 0.001, 0.5
    for name, skin, names in (("Leather", LEATHER, tuple(PANELS)), ("Base", BOARD, ("Base",)), ("Handles", STRAPS, ("Handle front", "Handle back"))):
        group = solver.create_group(name, "SHELL")
        p = group.param
        p.use_group_bounding_box_diagonal = False
        p.contact_gap, p.shell_density, p.shell_young_modulus, p.shell_poisson_ratio = 0.0013, skin["density"], skin["young"], 0.40
        p.bend, p.friction, p.enable_strain_limit, p.strain_limit_percent = skin["bend"], skin["friction"], True, skin["strain"]
        for piece in names:
            group.add(pieces[piece].obj.name)
            solver.set_rest_shape_source(group_uuid=group.uuid, object_name=pieces[piece].obj.name, source="UV_PATTERN", pattern_uv_map="Pattern", pattern_scale=1.0)
        if name == "Leather":
            leather = group
            p.keep_folds, p.fold_radius = True, 0.012
            for piece in names:                                 # stiffer where the leather lies double: at the top edge and the corner seams
                cut, firm = pieces[piece], pieces[piece].obj.vertex_groups.new(name="Firm")
                u, v = cut.uv.T
                inside = _half_width(PANELS[piece][0], v) - np.abs(u)
                faced = _smooth((v - HIGH + 0.036) / 0.012)
                seam = _smooth(1.5 - inside / ALLOWANCE) * (SEAM - skin["bend"]) / (TURNED - skin["bend"])
                for k, share in enumerate(np.maximum(faced, seam)):
                    if share > 0.0:
                        firm.add([k], float(share), "REPLACE")
            solver.add_material_map(group_uuid=group.uuid, parameter="bend", source_type="VERTEX_GROUP", source_name="Firm", target_value=TURNED)
    for name, kind, obj, density in (("Book", "PDRD", book, 700.0), ("Pouch", "SOLID", pouch, 220.0)):
        group = solver.create_group(name, kind)
        group.add(obj.name)
        p = group.param
        p.use_group_bounding_box_diagonal = False
        p.contact_gap, p.friction = 0.0013, 0.4
        if kind == "SOLID":
            p.solid_density, p.solid_young_modulus = density, 60.0
            solver.set_object_tet_settings(group_uuid=group.uuid, object_name=obj.name, tet_backend="TETGEN")      # keeps its surface as it is
        else:
            p.pdrd_density = density
    solver.param.frame_count = frame_count
    # ----- press the gussets, then sew
    for name in ("Gusset right", "Gusset left"):
        runs = pieces[name].runs
        middle = [runs["base"][len(runs["base"]) // 2], *runs["fold"], runs["top"][len(runs["top"]) // 2]]
        solver.set_fold_lines(leather.uuid, pieces[name].obj.name, [[int(k) for k in middle]], angle=FOLD, side="back")
    seams = []

    def sew(a, run_a, b, run_b, name, weld=True, **how):
        one, two = (pieces[p].runs[run] if isinstance(run, str) else run for p, run in ((a, run_a), (b, run_b)))
        seams.append((name, solver.sew_seam(pieces[a].obj.name, one, pieces[b].obj.name, two, name=name, weld=weld, **how)))
    ring = list(PANELS)
    for a, b in zip(ring, ring[1:] + ring[:1]):
        sew(a, "right", b, "left", f"Corner seam {a.lower()}", fold_angle=-80.0)
    for name in ring:
        sew(name, "base", "Base", name.split()[-1].lower(), f"Base seam {name.lower()}", fold_angle=-80.0)
    for side in ("Front", "Back"):
        strap = pieces["Handle " + side.lower()]
        for tag, rows in (("L", strap.grid[:sewn + 1, ::-1]), ("R", strap.grid[::-1][:sewn + 1])):    # both from the same corner of the box
            run = np.r_[rows[::-1, 0], rows[0, 1:-1], rows[:, -1], rows[-1, -2:0:-1]].tolist()
            sew(strap.name, run, side, f"handle {tag}", f"{strap.name} {tag}", weld=False, reverse=False)
    solver.arrange_on([pieces[f"Handle {side}"].obj.name for side in ("front", "back")], collider=plinth.name, clearance=0.004)
    print(f"{EXAMPLE}: {len(pieces)} pieces, {sum(len(p.uv) for p in pieces.values())} vertices, seams",
          [(name, s["gap_status"]) for name, s in seams])
    _finish(solver, pieces, (plinth, book, pouch))
    studio(0.86, detail=(-0.08, -0.08, PLINTH[2] + 0.26))
    return [p.obj for p in pieces.values()]


if __name__ == "__main__":
    build()
