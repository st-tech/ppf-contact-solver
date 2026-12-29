# File: tailor-umbrella.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Launch inside Blender (Scripting workspace, or
# `blender --python examples/blender/tailor-umbrella.py`) to sew the cover of an open walking umbrella.
#
# A walking umbrella lies open on the floor. Its cover is eight gores of thin green pongee, cut flat and a little small;
# the flat cut is the rest shape of the cloth. The steel frame does not move: Hold ties the cover to its ribs at the crown,
# the joints and the tips, and the cover draws itself taut over them.
# The seams:
#   Rib seam (eight)       each gore to the next along a rib, welded and felled
#   Tie band               the end of the strap to the edge of one gore; a button and a stud sit on the strap
# Transfer and Run as usual; the seams are listed under Tailor.

import math

import bpy
import numpy as np

EXAMPLE = "tailor-umbrella"
RIBS = 8                                    # gores of the canopy, and ribs
RIB, JOINT, PIVOT = 0.590, 0.235, 0.011     # crown to tip and crown to the stretcher's joint along a rib; radius of its hinge
STRETCHER, SLEEVE = 0.235, 0.013            # a stretcher; radius of its hinge on the runner
# GIVE and PULL are estimates, not measurements. A hollow hem straightens a little before it carries load, so its pull on the
# tips starts softly instead of all at once; 10 mm is a guess at how far the tips go meanwhile.
SPREAD, GIVE, PULL = 0.520, 0.010, 2.8      # radius of the tips, open; the hem gives this much before it is taut; its pull on a tip then, N
OPEN = 9.0                                  # degrees a rib leaves the crown below the horizontal
STEEL = 0.40                                # bending stiffness of a rib, N m2
WIRE, SHAFT = 0.0016, 0.005                 # radius of a rib and of the shaft
CROWN = 0.95                                # height of the crown over the floor
TOP = 0.007                                 # the cloth begins this far down the rib, under the cap
WIDER, HOLLOW = 0.002, 0.022                # the gore is cut this share wider than the frame, so it bows and folds a little between the ribs; the hollow of its hem
SHORT = 0.010                               # and this share shorter: the pull across the gores draws the seams up the ribs, so they must be taut
# No two gores are cut quite alike: metres wider at the hem, and longer, one pair for each. None is wider than drawn: it would hang slack.
CUTS = ((-0.0002, -0.0004), (-0.0016, 0.0002), (-0.0008, 0.0), (0.0, -0.0012), (-0.0011, -0.0006), (-0.0020, 0.0003), (-0.0005, -0.0009), (-0.0013, -0.0002))
BAND, BAND_WIDE, BAND_UP, BAND_TABLE = 0.170, 0.024, 0.190, -0.10   # the tie band: how long and wide it is, how far up the seam from the tip it is sewn in; its place on the table
BAND_ON = 1                                 # the gore it lies on: a low one, where it hangs free of the cover
TURN = 28.0                                 # degrees its inside looks past the camera
CLEAR = 0.0002                              # the solver keeps this much around the cloth, and as much around the steel
HEM, STITCH = 0.006, 0.0026                  # the hem is turned in this wide, twice; one stitch
FELL = 0.005                                # the seams are felled this wide, on the side where their stitches run
THICK = 0.0001                              # the cloth as it is drawn: umbrella pongee is about 0.1 mm thick
LIFT = WIRE + 2 * CLEAR + 0.0006            # the cloth starts this far off the middle of the ribs
NEEDLE = 0.0                                # the two edges of a seam start this far apart: they are welded, one edge from the start
PONGEE = dict(density=0.07, young=60000.0, poisson=0.35, bend=1.6, friction=0.3, strain=4.0, shear=0.011, shear_limit=30.0, fold_radius=0.012)
LIMITS = {"n": (12, 90)}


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
_RED, _GREEN, _CREAM, _NAVY = (0.26, 0.012, 0.016), (0.013, 0.057, 0.038), (0.42, 0.37, 0.26), (0.015, 0.021, 0.058)
TARTAN = ((0.0, _RED), (0.035, _GREEN), (0.24, _CREAM), (0.265, _GREEN), (0.33, _NAVY), (0.56, _GREEN), (0.60, _NAVY), (0.66, _GREEN), (0.70, _NAVY))

# threads: millimetres from one warp thread to the next, and from one weft thread to the next.
# weave: after how many threads it repeats, how many of them the warp lies over, how far it moves with each weft thread
# (0: at random, as in crepe). weft: how much paler the weft is than the warp, or what undyed yarn adds. melange: how unlike the yarns are.
# mottle: soft clouds a few millimetres wide, as in milled wool. relief: depth in millimetres. sheen: the bloom of loose fibre; above 0.1 dark wool shines like satin.
# slack: faint unevenness between the folds, in millimetres, chosen by eye: no cloth lies quite even. It is no fold: never raise it to stand for one.
# pucker: how high, in millimetres, the cloth ripples beside a seam and at a hem.
# fuzz: loose fibre standing off the cloth, 0 to 1 (fuzz.py).
# gloss: how rough a smooth cloth is. shine: how strongly it mirrors; none on a matte cloth, or a dark one turns grey at a flat angle. streak: how far the highlight is drawn out across
# the long smooth threads on top, 0 to 1, as on a lining.
# slubs: thick places of a yarn, a few centimetres long, how many and how thick. even: a combed yarn, without wide streaks, 0 to 1. rub: how much paler a fold is where it is worn.
# through: how much of the light passes through a single layer, 0 to 1, and clear: how much paler it leaves than the cloth is; less at seams and hems, which have more layers.
# gaps: how dark it is between the threads, less where the fibre is raised.
WEAVES = {
    "worsted": dict(slack=0.5, slubs=0.03, even=0.70, colour="navy", fuzz=0.12, threads=(0.36, 0.40), weave=(4, 2, -1), weft=1.5, melange=0.60, mottle=0.18, relief=0.12, sheen=0.04, pucker=0.25),
    "flannel": dict(slubs=0.15, colour="grey", fuzz=0.6, threads=(0.55, 0.60), weave=(4, 2, -1), weft=1.12, melange=0.42, mottle=0.30, relief=0.035, sheen=0.08, pucker=0.25, gaps=0.15),
    "poplin": dict(slubs=0.45, through=0.12, colour="ecru", fuzz=0.1, threads=(0.20, 0.36), weave=(2, 1, 1), weft=1.0, melange=0.10, mottle=0.03, relief=0.06, sheen=0.04, pucker=0.35),
    "denim": dict(slubs=1.0, rub=0.55, colour="indigo", fuzz=0.2, threads=(0.42, 0.58), weave=(4, 3, -1), weft=(0.150, 0.185, 0.235), melange=0.60, mottle=0.16, relief=0.20, sheen=0.04, fade=0.5, pucker=0.60),
    "crepe": dict(slubs=0.1, through=0.08, colour="burgundy", fuzz=0.03, threads=(0.45, 0.48), weave=(2, 1, 0), weft=1.15, melange=0.26, mottle=0.18, relief=0.16, sheen=0.0, pucker=0.30),
    "tartan": dict(slubs=0.15, colour="navy", fuzz=0.5, threads=(0.50, 0.50), weave=(4, 2, -1), weft=1.0, melange=0.25, mottle=0.05, relief=0.10, sheen=0.08, pucker=0.20),
    "twill": dict(slack=0.5, slubs=0.35, rub=0.10, colour="stone", fuzz=0.05, threads=(0.38, 0.50), weave=(3, 2, -1), weft=1.08, melange=0.18, mottle=0.07, relief=0.13, sheen=0.04, pucker=0.45),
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


def fabric(name, kind, colour=None, sett=0.16, middle=0.0, stripe=None, turned=False, across=False, uv="", fuzz=None, worn=0.35, wear=""):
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
    does that. Each object has its own, always the same. *wear*: the name of a float attribute on the points, 0 to 1,
    where denim is worn pale in broad patches (thigh, knee, seat); a vertex group does not reach the finished view.
    Denim also reads the ``ppf_wear`` of the finished view, where it has one."""
    if wear and "fade" not in WEAVES.get(kind, {}):
        raise ValueError(f"{kind} does not wear pale in broad patches: leave out wear")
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
        broad = 0.0
        if "fade" in f:
            # Pale by the garment's own patches, more so on ridges and seams and less in valleys, which the finished view tells: 1 to -1, and 0 without it.
            patch = s.add("Attribute", attribute_name=wear).outputs["Fac"] if wear else 0.0
            shape = s.add("Attribute", attribute_name="ppf_wear").outputs["Fac"]
            patch = s.math("MULTIPLY", patch, s.math("ADD", 1.0, s.math("MULTIPLY", s.math("MINIMUM", shape, 0.0), 0.6)))
            patch = s.math("MINIMUM", s.math("ADD", patch, s.math("MULTIPLY", s.math("MAXIMUM", shape, 0.0), 0.5)), 0.95)
            # On top of what else is rubbed: soft clouds, or they would look sprayed on.
            broad = s.math("MULTIPLY", patch, s.ramp(s.noise(s.vector(s.math("ADD", u, own), v), 28.0, 3.0), 0.25, 0.75, 0.55, 0.85))
            rubbed = s.math("SUBTRACT", s.math("ADD", rubbed, broad), s.math("MULTIPLY", rubbed, broad))
            # The weft goes with it: washed white again of the blue it took up. Beside it the pale warp still shows as lines.
            picks = s.mix(broad, picks, (0.38, 0.48, 0.61))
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
    if "fade" in f:
        # The dye makes the yarns of the warp unlike; the weft was never dyed. The paler it is washed, the less may be left, or its streaks outdo the twill.
        calm = s.math("DIVIDE", 0.55, s.math("ADD", 1.0, s.math("MULTIPLY", broad, 1.6)))
        calm = s.math("ADD", calm, s.math("MULTIPLY", seen, s.math("SUBTRACT", 1.0, calm)))
        uneven = s.math("MULTIPLY", uneven, calm)
        slub = s.math("MULTIPLY", slub, calm) if worn else 0.0
    clouds = s.math("MULTIPLY", s.math("SUBTRACT", s.noise(cloth, 260.0, 3.0), 0.5), 2.0 * f["mottle"])
    gaps = s.math("MULTIPLY", s.math("SUBTRACT", round_, 0.67), s.math("MULTIPLY", thread, f.get("gaps", 0.5)))
    light = s.math("ADD", 1.0, s.math("ADD", gaps, s.math("ADD", uneven, clouds)))
    base = s.mix(1.0, base, s.add("CombineColor", {"Red": light, "Green": light, "Blue": light}).outputs[0], "MULTIPLY")
    height = s.math("ADD", s.math("MULTIPLY", round_, thread), s.math("MULTIPLY", s.math("SUBTRACT", top, over / count), s.math("MULTIPLY", weave, 0.6)))
    if worn:
        height = s.math("ADD", height, s.math("MULTIPLY", slub, 1.2))
    bump = s.add("Bump", {"Height": height, "Strength": 0.6, "Distance": 0.001 * f["relief"]})
    large = s.math("MULTIPLY", s.math("MULTIPLY", near, near), s.math("MULTIPLY", ripple, f["pucker"]))
    if "slack" in f:
        # Low swellings, 1 to 3 cm wide and half as long again along the warp, fixed to the pattern.
        lying = s.vector(s.math("ADD", u, own), s.math("MULTIPLY", v, 0.65))
        large = s.math("ADD", large, s.math("MULTIPLY", s.math("ADD", s.noise(lying, 45.0, 1.0), s.math("MULTIPLY", s.noise(lying, 110.0, 1.0), 0.35)), f["slack"]))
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
        # The finished view tells how many layers lie here, with a sharp border: at a turned edge, in a seam's allowance,
        # and both where they cross. Each one more halves the light (chosen by eye). Cloth without such a view reads 0: one layer.
        def told(name):
            return s.add("Attribute", attribute_name=name).outputs["Fac"]

        plies = told("ppf_piece_plies")
        for what in ("strip", "allowance"):
            inside = s.ramp(told(f"ppf_{what}_depth"), -0.0001, 0.0001)
            more = s.math("MULTIPLY", inside, s.math("SUBTRACT", told(f"ppf_{what}_layers"), 1.0))
            plies = s.math("MULTIPLY", plies, s.math("ADD", 1.0, more))
        layers = s.math("POWER", 0.5, s.math("SUBTRACT", s.math("MAXIMUM", 1.0, plies), 1.0))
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
    """Delete what an earlier run made: every object, mesh and material tagged with this example's key."""
    for obj in [o for o in bpy.data.objects if o.get("ppf_example") == EXAMPLE]:
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data is not None and data.users == 0:
            for collection in (bpy.data.meshes, bpy.data.lights, bpy.data.cameras):
                if data.name in collection and collection[data.name] == data:
                    collection.remove(data)
                    break
    for material in [m for m in bpy.data.materials if m.get("ppf_example") == EXAMPLE and m.users == 0]:
        bpy.data.materials.remove(material)


# ----- the frame ------------------------------------------------------------------------------------------------

HALF = math.pi / RIBS                       # half the angle between two ribs


def _rib(slope, pull, n=237):
    """A rib that leaves the crown at *slope*: a straight steel beam, hinged there and held by the stretcher at its
    joint. *pull* newtons of the cover on its tip, inwards and a little down, and a share of it spread along the rib,
    bend it. Returns the points (r, z), the angle below the horizontal, and the arc length of each."""
    s = np.linspace(0.0, RIB, n)
    ds, k, tilt, load = s[1], int(round(JOINT / RIB * (n - 1))), math.radians(12.0), 0.55 * pull
    theta = np.full(n, slope)
    for _ in range(300):
        r, z = (np.r_[0.0, np.cumsum((g[1:] + g[:-1]) / 2 * ds)] for g in (np.cos(theta), -np.sin(theta)))
        moment = pull * ((r[-1] - r) * math.sin(tilt) + (z - z[-1]) * math.cos(tilt)) + 0.5 * load * (RIB - s) ** 2
        moment[:k] = moment[k] * s[:k] / s[k]
        bend = moment / STEEL
        new = slope + np.r_[0.0, np.cumsum((bend[1:] + bend[:-1]) / 2 * ds)]
        done = np.abs(new - theta).max() < 1e-9
        theta = 0.5 * (theta + new)
        if done:
            break
    return r + PIVOT, z, theta, s


def _taut(slope, more=0.0):
    """The rib in balance with the cover. The hem is hollow and gives a little: its pull on the tips begins GIVE inside
    their open radius and grows with the square of the way. *more*: how far the tips swing beyond that."""
    begin = SPREAD + more - GIVE
    if PIVOT + RIB * math.cos(slope) <= begin:
        return _rib(slope, 0.0)
    low, high = 0.0, 20.0
    for _ in range(34):
        pull = 0.5 * (low + high)
        low, high = (pull, high) if _rib(slope, pull)[0][-1] > begin + GIVE * math.sqrt(pull / PULL) else (low, pull)
    return _rib(slope, high)


def _runner(rib):
    """The height of the runner's hinges under the crown: a stretcher reaches from there to the joint."""
    r, z, _, s = rib
    return np.interp(JOINT, s, z) - math.sqrt(STRETCHER ** 2 - (np.interp(JOINT, s, r) - SLEEVE) ** 2)


def _tube(path, side, radius, sides=8):
    """A closed tube along *path*; *side*: a direction across it that the path never turns to. Returns its points, its faces, and the grain at
    each corner of each face: metres round the tube, and along it shortened to a fiftieth, so the marks of drawing run lengthwise."""
    path, radius = np.asarray(path, float), np.broadcast_to(radius, len(path))
    way = np.gradient(path, axis=0)
    way /= np.linalg.norm(way, axis=1)[:, None]
    other = np.cross(way, side)
    other /= np.linalg.norm(other, axis=1)[:, None]
    third = np.cross(way, other)
    a = 2 * np.pi * np.arange(sides) / sides
    rings = path[:, None] + radius[:, None, None] * (np.cos(a)[None, :, None] * other[:, None] + np.sin(a)[None, :, None] * third[:, None])
    n, faces, grain = len(path), [], []
    turn = 2 * np.pi * radius.max() / sides
    down = 0.02 * np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    for i in range(n - 1):
        for k in range(sides):
            m = (k + 1) % sides
            faces.append((i * sides + k, i * sides + m, (i + 1) * sides + m, (i + 1) * sides + k))
            grain += [(k * turn, down[i]), ((k + 1) * turn, down[i]), ((k + 1) * turn, down[i + 1]), (k * turn, down[i + 1])]
    for middle, first, turned in ((n * sides, 0, True), (n * sides + 1, (n - 1) * sides, False)):       # the ends, as fans: no slivers
        for k in range(sides):
            a, b = first + k, first + (k + 1) % sides
            faces.append((middle, b, a) if turned else (middle, a, b))
            grain += [(0.0, 0.0)] * 3
    return np.vstack([rings.reshape(-1, 3), path[0], path[-1]]), faces, grain


def _frame_points(rib, azimuths, rings=40):
    """All steel parts at one pose: the same points and faces in the same order for every pose."""
    r, z, theta, s = rib
    down = _runner(rib)
    axis = lambda *spots: [(0.0, 0.0, h) for h in spots]
    parts = [_tube(axis(0.074, 0.071, 0.030, 0.029, -0.3, -0.6, -0.70), (1.0, 0.0, 0.0), (0.0030, 0.0042, 0.0062, SHAFT, SHAFT, SHAFT, SHAFT), 32),
             _tube(axis(0.030, 0.024, 0.014, 0.0075, 0.0048, 0.0030), (1.0, 0.0, 0.0), (0.0068, 0.0080, 0.0140, 0.0185, 0.0205, 0.0205), 32),    # the cap over the hole
             _tube(axis(-0.6300, -0.6308, -0.6318, -0.6440, -0.6480), (1.0, 0.0, 0.0), (0.0074, 0.0088, 0.0092, 0.0092, 0.0070), 32),            # the collar where the handle begins
             _tube(axis(0.004, 0.0, -0.004), (1.0, 0.0, 0.0), PIVOT, 32),                                    # the notch at the crown
             _tube(axis(down + 0.004, down - 0.004, down - 0.006, down - 0.055), (1.0, 0.0, 0.0), (SLEEVE, SLEEVE, 0.0085, 0.0085), 32)]
    at = np.linspace(0.0, RIB, rings)
    jr, jz, jt = (np.interp(JOINT, s, v) for v in (r, z, theta))
    for a in azimuths:
        out, across = np.array((math.cos(a), math.sin(a), 0.0)), np.array((-math.sin(a), math.cos(a), 0.0))
        line = np.interp(at, s, r)[:, None] * out + np.interp(at, s, z)[:, None] * np.array((0.0, 0.0, 1.0))
        parts.append(_tube(line, across, WIRE))
        tip, way = line[-1], out * math.cos(theta[-1]) - np.array((0.0, 0.0, math.sin(theta[-1])))
        parts.append(_tube([tip - 0.002 * way, tip + 0.002 * way, tip + 0.008 * way, tip + 0.012 * way], across, (0.0019, 0.0024, 0.0026, 0.0014)))
        joint = jr * out + np.array((0.0, 0.0, jz)) - 0.003 * (out * math.sin(jt) + np.array((0.0, 0.0, math.cos(jt))))   # hung under the rib
        parts.append(_tube(np.linspace(SLEEVE * out + np.array((0.0, 0.0, down)), joint, 8), across, 0.0013))
    points, faces, grain, count = [], [], [], 0
    for k, (p, f, g) in enumerate(parts):
        grain += [(x + 0.1 * k, y) for x, y in g]
        points.append(p)
        faces += [tuple(i + count for i in face) for face in f]
        count += len(p)
    return np.vstack(points) + np.array((0.0, 0.0, CROWN)), faces, grain


def _round(mesh):
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.set_sharp_from_angle(angle=math.radians(38.0))


def _handle():
    """The crook, bent from a round stick; the shaft ends in it. It carries what the wood needs to know: the place along the stick."""
    bend, size = 0.046, 0.0118
    turn = np.linspace(0.0, math.pi, 40)
    line = [(0.0, 0.0, h) for h in (-0.640, -0.642, -0.66, -0.70, -0.735)]
    line += [(bend - bend * math.cos(t), 0.0, -0.75 - bend * math.sin(t)) for t in turn]
    line += [(2 * bend, 0.0, h) for h in (-0.735, -0.724, -0.7180, -0.7150)]
    line = np.array(line)
    radius = np.full(len(line), size)
    radius[[0, 1, 2, -3, -2, -1]] = 0.0080, 0.0095, 0.0110, 0.0113, 0.0090, 0.0050
    points, faces, _ = _tube(line, (0.0, 1.0, 0.0), radius, 32)
    points = np.c_[points[:, :2] @ np.array(((math.cos(HALF), math.sin(HALF)), (-math.sin(HALF), math.cos(HALF)))), points[:, 2]]     # it points between two ribs
    mesh = bpy.data.meshes.new("Handle")
    mesh.from_pydata((points + np.array((0.0, 0.0, CROWN))).tolist(), [], faces)
    _round(mesh)
    down = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    a, size = np.tile(2 * np.pi * np.arange(32) / 32, len(line)), np.repeat(radius, 32)
    grain = np.c_[np.r_[size * np.cos(a), 0.0, 0.0] + 0.02, np.r_[size * np.sin(a), 0.0, 0.0], np.r_[np.repeat(down, 32), down[0], down[-1]]]
    for name in ("wood", "wood_far"):
        mesh.attributes.new(name, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", grain.astype("f4").ravel())
    for name, value in (("wood_joint", 1.0), ("wood_rings", 1.0)):
        mesh.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", [value] * len(points))
    obj = bpy.data.objects.new("Handle", mesh)
    obj["ppf_example"] = EXAMPLE
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _frame(rib, azimuths):
    """The frame, one object that stands still."""
    points, faces, grain = _frame_points(rib, azimuths)
    mesh = bpy.data.meshes.new("Frame")
    mesh.from_pydata(points.tolist(), [], faces)
    _round(mesh)
    mesh.uv_layers.new(name="Grain").uv.foreach_set("vector", np.array(grain, np.float32).ravel())
    obj = bpy.data.objects.new("Frame", mesh)
    obj["ppf_example"] = EXAMPLE
    bpy.context.scene.collection.objects.link(obj)
    return obj


# ----- the gore, flat on the table --------------------------------------------------------------------------------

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


def _along(curve, cells):
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    s = np.linspace(0.0, d[-1], cells + 1)
    return np.stack([np.interp(s, d, curve[:, k]) for k in range(2)], axis=-1)


class CanopyPanel:
    """The panel between two ribs, laid flat. Between neighbours the open cover is a part of a cylinder, its straight
    lines level, so it unrolls without a stretch: half its width is the rib's radius times the sine of half the angle,
    and the sides bow out because the rib is bent. It is cut a little shorter, so the open cover is taut along the ribs, and its hem
    is hollow, for the pull runs from tip to tip along it."""

    def __init__(self, rib, n, wider=0.0, longer=0.0):
        r, z, theta, s = rib
        r, z = r + LIFT * np.sin(theta), z + LIFT * np.cos(theta)            # the cloth lies on the ribs
        keep = s >= TOP - 1e-9
        self.r, self.z = r[keep], z[keep]
        half = self.r * math.sin(HALF) - NEEDLE / 2                          # two seam edges start side by side on a rib
        fall = np.r_[0.0, np.cumsum(np.hypot(np.diff(self.r) * math.cos(HALF), np.diff(self.z)))]
        self.half, self.v = half * (1.0 + WIDER + 0.5 * wider / half[-1]), (fall[-1] - fall) * (1.0 - SHORT + longer / fall[-1])
        side = np.c_[self.half, self.v]
        h = np.linalg.norm(np.diff(side, axis=0), axis=1).sum() / n
        t = np.linspace(-1.0, 1.0, 121)
        hem = np.c_[self.half[-1] * t, HOLLOW * (1.0 - t * t)]
        top = np.array([side[0], side[0] * (-1.0, 1.0)])
        outline = [("hem", hem, max(3, round(2 * self.half[-1] / h))), ("right", side[::-1], n),
                   ("crown", top, max(1, round(2 * self.half[0] / h))), ("left", side * (-1.0, 1.0), n)]
        self.runs, ring = {}, []
        for key, curve, cells in outline:
            start = len(ring)
            ring += list(_along(curve, cells)[:-1])
            self.runs[key] = list(range(start, start + cells + 1))
        for run in self.runs.values():
            run[-1] %= len(ring)
        ring = np.array(ring)
        lines = [(i, (i + 1) % len(ring)) for i in range(len(ring))]
        wide = h * math.sqrt(3) / 2
        across, rows = int(self.half[-1] / wide) + 1, int(self.v[0] / h) + 3
        fill = np.array([(i * wide, (j + 0.5 * (i % 2)) * h) for i in range(-across, across + 1) for j in range(-1, rows)])
        fill = fill[_inside(fill, ring)]
        fill = fill[_to_segments(fill, ring, np.roll(ring, -1, axis=0)) > 0.55 * h]
        pts = np.vstack([ring, fill])
        from mathutils.geometry import delaunay_2d_cdt
        for turn in range(8):                                                # triangulate, then even the points out
            out = delaunay_2d_cdt([tuple(p) for p in pts], lines, [], 1, 1e-7)
            uv, tri = np.array([tuple(p) for p in out[0]]), np.array(out[2])
            if len(uv) != len(pts):
                raise ValueError("the outline of the gore crosses itself")
            if turn == 7:
                break
            e = _mesh_edges(tri)
            e = np.vstack([e, e[:, ::-1]])
            total = np.zeros_like(uv)
            np.add.at(total, e[:, 0], uv[e[:, 1]])
            pts = uv.copy()
            pts[len(ring):] = (total / np.maximum(np.bincount(e[:, 0], minlength=len(uv)), 1)[:, None])[len(ring):]
        a, b = uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]]
        back = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0
        tri[back] = tri[back][:, ::-1]
        self.uv, self.tri, self.h = uv, tri, h
        run = self.runs["left"]                                              # crown to tip
        down = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(uv[run], axis=0), axis=1))]
        self.ties = [0, int(np.argmin(np.abs(down - (JOINT - TOP) * (1.0 - SHORT)))), n]     # sewn to the rib at the crown, the joint, the tip

    def on_frame(self, azimuth, uv=None, lift=0.0):
        """Its points on the open frame, or those at *uv* on it, *lift* over the cloth, the middle of the gore at *azimuth*."""
        uv = self.uv if uv is None else uv
        r, z, half = (np.interp(uv[:, 1], self.v[::-1], g[::-1]) for g in (self.r, self.z, self.half))
        fall = np.interp(uv[:, 1], self.v[::-1], np.arctan2(-np.gradient(self.z), np.gradient(self.r) * math.cos(HALF))[::-1])
        r, z = r + lift * np.sin(fall) / math.cos(HALF), z + lift * np.cos(fall)
        side = uv[:, 0] / half * (r * math.sin(HALF) - NEEDLE / 2)
        out, across = np.array((math.cos(azimuth), math.sin(azimuth), 0.0)), np.array((-math.sin(azimuth), math.cos(azimuth), 0.0))
        return (r * math.cos(HALF))[:, None] * out + side[:, None] * across + (z + CROWN)[:, None] * np.array((0.0, 0.0, 1.0))


class Band:
    """The tie band: a straight strip whose end is caught in the seam at the right edge of *gore*. It starts out laid across the gore."""

    def __init__(self, gore):
        edge = gore.runs["right"]                                            # from the tip up
        wide, long = max(2, round(BAND_WIDE / gore.h)), round(BAND / gore.h)
        first = round(BAND_UP / gore.h)
        self.sewn = edge[first:first + wide + 1]
        rows = gore.uv[self.sewn]
        self.on_gore = np.array([(u - k * gore.h, v) for k in range(long + 1) for u, v in rows])
        up = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(rows, axis=0), axis=1))]
        self.uv = np.array([(-k * gore.h, y) for k in range(long + 1) for y in up])
        m = wide + 1
        self.tri = np.array([t for k in range(long) for j in range(wide) for a in (k * m + j,)
                             for t in ((a, a + 1, a + m), (a + 1, a + m + 1, a + m))])
        self.end, self.button = list(range(m)), (float(self.uv[(long - 1) * m][0]), 0.5 * float(up[-1]))


def _cloth_piece(name, gore, xyz, table):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(map(float, p)) for p in xyz], [], [tuple(map(int, t)) for t in gore.tri])
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    obj = bpy.data.objects.new(name, mesh)
    obj["ppf_example"] = EXAMPLE
    bpy.context.scene.collection.objects.link(obj)
    layer = mesh.uv_layers.new(name="Pattern")
    corner = np.empty(len(mesh.loops), int)
    mesh.loops.foreach_get("vertex_index", corner)
    layer.uv.foreach_set("vector", (gore.uv + np.asarray(table))[corner].astype("f4").ravel())
    return obj


def _disc(name, heights, radii, material):
    """A small turned part that stands on the cloth: a button or a stud."""
    around, sides, last = np.linspace(0.0, 2 * math.pi, 32, endpoint=False), 32, 32 * (len(radii) - 1)
    points = np.array([(r * math.cos(t), r * math.sin(t), h) for r, h in zip(radii, heights) for t in around]
                      + [(0.0, 0.0, heights[0]), (0.0, 0.0, heights[-1])])   # turned rings, and the middle of either face
    faces = [(k + i, k + (i + 1) % sides, k + sides + (i + 1) % sides, k + sides + i) for k in range(0, last, sides) for i in range(sides)]
    faces += [f for i in range(sides) for f in ((last + sides, (i + 1) % sides, i), (last + sides + 1, last + i, last + (i + 1) % sides))]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points.tolist(), [], faces)
    _round(mesh)
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    obj["ppf_example"] = EXAMPLE
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _lay_down(frame, handle, cloth):
    """Lay the umbrella on the floor as one puts it down open: it rests on the tips of ribs 1 and 2 and on its handle, with its inside to the camera."""
    def read(obj):
        co = np.empty(3 * len(obj.data.vertices), np.float32)
        obj.data.vertices.foreach_get("co", co)
        return co.reshape(-1, 3).astype(float) - (0.0, 0.0, CROWN)
    a = math.radians(TURN)
    down = np.array((math.cos(HALF), math.sin(HALF), 0.0))                   # between the two ribs
    steel, wood = read(frame), read(handle)
    ups = [math.sin(t) * np.array((0.0, 0.0, 1.0)) - math.cos(t) * down for t in np.linspace(0.0, 0.5 * math.pi, 3601)]
    up = min(ups, key=lambda u: abs((steel @ u).min() - (wood @ u).min()))   # where both are equally low
    side = np.cross(up, down) / np.linalg.norm(np.cross(up, down))
    ahead = np.cross(side, up)                                               # level, from the handle towards the crown or back
    ahead, side = (ahead, side) if ahead[2] < 0 else (-ahead, -side)         # the way its inside looks
    turned = np.array((math.sin(a) * ahead + math.cos(a) * side, -math.cos(a) * ahead + math.sin(a) * side, up))
    floor, middle = (steel @ up).min(), turned[:2] @ (0.0, 0.0, -0.25)
    for obj in (frame, handle, *cloth):
        co = read(obj) @ turned.T - (*middle, floor)
        obj.data.vertices.foreach_set("co", co.astype(np.float32).ravel())
        obj.data.update()


def _finish(solver, gores, pieces, strip, band, frame, handle):
    """What is only seen: the finished view in umbrella cloth, steel, wood, the button of the band and the stud on its other side."""
    cloth, steel = fabric("Umbrella Cloth", "pongee", "bottle", uv="Pattern"), trimming("Umbrella Steel", "metal", "steel", uv="Grain", worn=0.08)
    wood, horn = trimming("Umbrella Crook", "wood", "beech"), trimming("Umbrella Horn", "horn")
    for material in (cloth, steel, wood, horn):
        material["ppf_example"] = EXAMPLE
    for objects, material in (([*pieces, strip], cloth), ([frame], steel), ([handle], wood)):
        for obj in objects:
            obj.data.materials.append(material)
    thread = trimming("Umbrella Thread", "thread", "bottle")
    thread["ppf_example"] = EXAMPLE
    for gore, piece in zip(gores, pieces):                                   # a narrow hem, turned in and stitched
        solver.turn_edge(piece.name, gore.runs["hem"], width=HEM, layers=3.0)
    solver.add_finished_view([pieces[0].name], thickness=THICK, smoothness=2)
    u, v = band.button
    for part, inside in ((_disc("Button", (0.0001, 0.0008, 0.0021, 0.0026, 0.0024), (0.0052, 0.0060, 0.0060, 0.0050, 0.0036), horn), False),
                         (_disc("Stud", (0.0001, 0.0006, 0.0012, 0.0014), (0.0048, 0.0050, 0.0042, 0.0020), steel), True)):
        # A rigid body on either side of the strap, sewn to it: each has a weight and keeps off the strap and the cover.
        solver.fasten(part.name, strip.name, at=(u, v + BAND_TABLE), lift=CLEAR, inside=inside, simulate=True,
                      material="brass" if inside else "horn")
    for k, (gore, piece) in enumerate(zip(gores, pieces)):                   # a lockstitch shows on both sides of the cloth
        for inside in (False, True):
            for row, run, offset in (("Hem", "hem", HEM - 0.001), ("Seam", "left", 0.004)):
                done = solver.topstitch(piece.name, gore.runs[run], offset=offset, length=STITCH, gap=0.0006, thread=0.0002, inside=inside,
                                        name=f"{row} stitches {k + 1}{' inside' if inside else ''}", material=thread.name)
                bpy.data.objects[done["object"]]["ppf_example"] = EXAMPLE    # so that a second build replaces it
    studio(1.10)


# ----- the scene ------------------------------------------------------------------------------------------------

def build(n: int = 48):
    """Walking umbrella, open on the floor.

    A walking umbrella with eight gores cut flat and sewn edge to edge. The cover is sewn to the curved steel ribs at the
    crown, the joints and the tips, and is cut a little short, so it draws taut along them; its tie band, with a button, hangs loose from a
    seam. The umbrella lies open on the floor, on two of its tips and its handle. ``n`` is the number of cells along a rib.
    """
    solver = _resolve_solver()
    solver.clear()
    _remove_example_data()
    rib = _taut(math.radians(OPEN))
    azimuths = [2 * math.pi * k / RIBS for k in range(RIBS)]                 # of the ribs; gore k lies between k and k + 1
    frame = _frame(rib, azimuths)
    handle = _handle()
    gores = [CanopyPanel(rib, n, *CUTS[k % len(CUTS)]) for k in range(RIBS)]
    pieces = [_cloth_piece(f"Gore {k + 1}", gore, gore.on_frame(2 * math.pi * (k + 0.5) / RIBS), (0.45 * k, 0.0)) for k, gore in enumerate(gores)]
    gore = gores[0]                                                          # all have the same edges, point for point
    band = Band(gores[BAND_ON])
    strip = _cloth_piece("Tie band", band, gores[BAND_ON].on_frame(2 * math.pi * (BAND_ON + 0.5) / RIBS, band.on_gore, np.interp(-band.uv[:, 0], (0.0, 0.03), (0.0022, 0.0050))), (0.0, BAND_TABLE))
    _lay_down(frame, handle, [*pieces, strip])
    static = solver.create_group("Frame", "STATIC")
    static.add(frame.name)
    static.param.use_group_bounding_box_diagonal = False
    static.param.contact_gap, static.param.contact_offset, static.param.friction = 0.0010, CLEAR, 0.2
    cloth, double = solver.create_group("Pongee", "SHELL"), solver.create_group("Strap", "SHELL")
    # The strap is sewn of two layers: twice the weight, which also doubles its stiffness. Its stitches keep the layers from
    # sliding on each other, which stiffens it more: twice again is an estimate.
    for group, layers, stitched in ((cloth, 1.0, 1.0), (double, 2.0, 2.0)):
        p = group.param
        p.use_group_bounding_box_diagonal = False
        p.contact_gap, p.contact_offset = 0.0010, CLEAR
        p.shell_density, p.shell_young_modulus, p.shell_poisson_ratio = layers * PONGEE["density"], PONGEE["young"], PONGEE["poisson"]
        p.bend, p.friction = stitched * PONGEE["bend"], PONGEE["friction"]
        p.enable_strain_limit, p.strain_limit_percent = True, PONGEE["strain"]
        p.enable_shear_ratio, p.shear_ratio, p.shear_limit_degrees = True, PONGEE["shear"], PONGEE["shear_limit"]
        p.keep_folds, p.fold_radius = True, PONGEE["fold_radius"]
    for obj in pieces + [strip]:
        group = double if obj is strip else cloth
        group.add(obj.name)
        solver.set_rest_shape_source(group_uuid=group.uuid, object_name=obj.name, source="UV_PATTERN",
                                     pattern_uv_map="Pattern", pattern_scale=1.0)
    # The air drags with the square of the speed, as it does on a flat sheet; Low Speed Drag, a fitted aid that brings slow
    # cloth to rest, is not needed here.
    solver.param.real_air, solver.param.real_air_low_speed = True, 0.0
    solver.param.frame_count = 60                                            # it is at rest after about 30
    left, right = [g.runs["left"] for g in gores], [g.runs["right"][::-1] for g in gores]     # each from the crown to the tip
    for k in range(RIBS):                                                    # the side of gore k at the greater azimuth meets the next one
        j = (k + 1) % RIBS
        solver.sew_seam(pieces[k].name, right[k], pieces[j].name, left[j], name=f"Rib seam {j + 1}", weld=True, welded=True,
                        allowance="felled", allowance_width=FELL, allowance_on=pieces[j].name)
    solver.sew_seam(strip.name, band.end, pieces[BAND_ON].name, band.sewn, name="Tie band", weld=True)
    solver.set_scene_parameters(post_snap_exactly=False)                     # the pieces stay as solved; the finished view joins them
    for k, obj in enumerate(pieces):                                         # each tie goes through both edges of the seam
        solver.hold_edge(obj.name, [run[i] for run in (left[k], right[k]) for i in gore.ties], body=frame.name)
    print(f"{EXAMPLE}: {len(pieces)} gores, {sum(len(g.uv) for g in gores) + len(band.uv)} vertices, cells {1000 * gore.h:.1f} mm")
    _finish(solver, gores, pieces, strip, band, frame, handle)
    return pieces


if __name__ == "__main__":
    build()
