# File: mesh_ops/fuzz_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Loose fibers on the finished view, for the render. They are an object of their own,
# of hair curves, which reads the finished cloth on every frame: Cycles draws curves
# as hair only from such an object. A fiber roots in the pattern, so it stays on its
# spot of the cloth while that moves.
#
# From afar many fibers are thinner than a pixel. Fewer and thicker ones stand for
# them then, by how near the camera comes. That is settled once, when the look is
# set, or fibers would come and go in a film.

import functools

import bpy  # pyright: ignore
import numpy as np
from mathutils import Vector  # pyright: ignore

from ..core.numpy_mesh_utils import loop_vertex_indices
from ..core.utils import get_id_fcurves
from ..i18n.text import iface_
from . import finished_ops

NAME, MARK = "Fuzz", "ppf_fuzz"
_LOOSE = "ppf_fuzz_pale"
# Fibers on a square meter where the look is 1, how long a usual one is, and how thick, in meters.
_COUNT, _LONG, _THICK = 8.0e6, 0.0008, 0.000014
# How far they stand off the cloth, in radians, how much they wind, and the share of long single ones.
_LIFT, _CURL, _STRAY = 0.75, 0.55, 0.03
_POINTS = 8
# The share of the light a fiber throws back off its surface, the share it lets straight
# through, which shows against the light only, and how rough both are.
_GLOSS, _CLEAR, _ROUGH = 0.01, 0.04, 0.6
# Where a pixel is wider than this, in meters, fewer stand for all, but at least this share.
_PIXEL, _LEAST = 0.00005, 0.05


def fibers(view):
    """The object with the fibers of *view*, or None."""
    return next((obj for obj in bpy.data.objects if obj.get(MARK) and obj.parent == view), None)


def _pixel(scene, view) -> float:
    """In meters, how wide a pixel is on the cloth of *view* where the camera comes nearest to
    it, over the frames of the scene."""
    camera = scene.camera
    if camera is None or camera.type != "CAMERA":
        return _PIXEL
    frames = [scene.frame_current]
    curves = {}
    action = camera.animation_data.action if camera.animation_data else None
    if action is not None and camera.parent is None and not camera.constraints:
        curves = {curve.array_index: curve for curve in get_id_fcurves(camera) if curve.data_path == "location"}
        frames = np.unique(np.linspace(scene.frame_start, scene.frame_end, 24).round().astype(int)).tolist()
    least = np.inf
    corners = np.array([view.matrix_world @ c for c in map(Vector, view.bound_box)])
    low, high = corners.min(axis=0), corners.max(axis=0)
    for frame in frames:
        eye = np.array(camera.matrix_world.translation)
        for axis, curve in curves.items():
            eye[axis] = curve.evaluate(frame)
        least = min(least, float(np.linalg.norm(eye - np.clip(eye, low, high))))
    render, lens = scene.render, camera.data
    side = max(render.resolution_x, render.resolution_y) * render.resolution_percentage / 100.0
    if lens.type == "ORTHO":
        return lens.ortho_scale / side
    return max(least, lens.clip_start) * lens.sensor_width / (lens.lens * side)


def _nodes(view, kinds, uv, per_meter, crowd):
    """The group that grows the fibers. *kinds*: ``(material of the cloth, that of its fibers)``.
    *uv*: the map the materials read, with *per_meter* units on a meter of cloth. *crowd*: the
    share of the fibers that is drawn.

    Each face has a number of its own that no frame changes, unlike its index: rounding a sharp
    fold adds faces. All that is random about a fiber comes from that number and its own in the face."""
    n = finished_ops._Nodes("Finished View Fuzz")
    end = n.socket("OUTPUT")
    much = n.add("ShaderNodeValue")
    much.name = NAME
    cloth = n.add("GeometryNodeObjectInfo", [("Object", view)], transform_space="RELATIVE").outputs["Geometry"]
    index, position = n.out("GeometryNodeInputIndex"), n.out("GeometryNodeInputPosition")

    def sample(value, at, domain="CORNER", kind="FLOAT_VECTOR"):
        return n.out("GeometryNodeSampleIndex", [("Geometry", cloth), ("Value", value), ("Index", at)], data_type=kind, domain=domain)

    def whole(operation, a, b):
        return n.out("FunctionNodeIntegerMath", [(0, a), (1, b)], operation=operation)

    # The faces, as points. Which cloth, how large on the pattern, and whether in sight.
    first = n.out("GeometryNodeCornersOfFace", [("Face Index", index)])
    map_ = n.named(uv, "FLOAT_VECTOR")
    at = [n.out("GeometryNodeFieldAtIndex", [("Value", map_), ("Index", n.out(
        "GeometryNodeOffsetCornerInFace", [("Corner Index", first), ("Offset", k)]))], data_type="FLOAT_VECTOR", domain="CORNER")
        for k in (0, 1, 2, -1)]
    size = n.times(0.5 / per_meter ** 2, n.add("ShaderNodeVectorMath", [(0, n.vector("CROSS_PRODUCT", n.vector(
        "SUBTRACT", at[2], at[0]), n.vector("SUBTRACT", at[3], at[1])))], operation="LENGTH").outputs["Value"])
    kind = None
    for k, (material, _own) in enumerate(kinds):
        here = n.times(n.number(n.out("GeometryNodeMaterialSelection", [("Material", material)])), k + 1.0)
        kind = here if kind is None else n.math("ADD", kind, here)
    camera = n.out("GeometryNodeInputActiveCamera")
    seen = n.add("GeometryNodeObjectInfo", [("Object", camera)], transform_space="RELATIVE")
    lens = n.add("GeometryNodeCameraInfo", [("Camera", camera)])
    normal = n.add("GeometryNodeInputNormal").outputs["Normal"]
    toward = n.vector("NORMALIZE", n.vector("SUBTRACT", seen.outputs["Location"], position))
    facing = n.compare(n.add("ShaderNodeVectorMath", [(0, toward), (1, normal)], operation="DOT_PRODUCT").outputs["Value"], -0.5, "GREATER_THAN")
    turned = n.add("FunctionNodeInvertMatrix", [("Matrix", seen.outputs["Transform"])]).outputs["Matrix"]
    placed = n.out("FunctionNodeProjectPoint", [("Vector", n.out("FunctionNodeTransformPoint", [("Vector", position), ("Transform", turned)])),
                                                ("Transform", lens.outputs["Projection Matrix"])])
    x, y, _z = n.add("ShaderNodeSeparateXYZ", [(0, n.vector("ABSOLUTE", placed))]).outputs
    inside = n.logic("AND", n.compare(x, 1.15, "LESS_THAN"), n.compare(y, 1.15, "LESS_THAN"))
    # Without a camera nothing is hidden from it.
    none = n.compare(n.add("ShaderNodeVectorMath", [(0, lens.outputs["Sensor"])], operation="LENGTH").outputs["Value"], 0.0, "EQUAL")
    shown = n.logic("AND", n.compare(kind, 0.5, "GREATER_THAN"), n.logic("OR", none, n.logic("AND", facing, inside)))
    # Its own number, not that of the cloth's face it is a part of: the narrow faces round a
    # rim share that one, and would all grow the same tuft.
    number = index

    def random(seed, who, low=0.0, high=1.0):
        return n.out("FunctionNodeRandomValue", [("Min", low), ("Max", high), ("ID", who), ("Seed", seed)], data_type="FLOAT")

    # Thicker and thinner patches of a few millimeters and of centimeters, as worn cloth has.
    spot = n.scaled(at[0], 1.0 / per_meter)
    patch = n.math("ADD", *(n.out("ShaderNodeTexNoise", [("Vector", spot), ("Scale", scale), ("Detail", 1.0)]) for scale in (260.0, 35.0)))
    patch = n.math("ADD", 0.25, n.times(1.5, n.ramp(patch, 0.7, 1.3)))
    count = n.times(n.times(size, patch), n.times(_COUNT * crowd, much.outputs[0]))
    count = n.math("FLOOR", n.math("ADD", count, random(0, number)))
    field = n.group.nodes.new("GeometryNodeCaptureAttribute")
    field.domain = "FACE"
    n.group.links.new(cloth, field.inputs["Geometry"])
    corners = n.add("GeometryNodeCornersOfFace", [("Face Index", index)]).outputs["Total"]
    for name, sort, value in (("Kind", "FLOAT", kind), ("First", "INT", first), ("Number", "INT", number), ("Corners", "INT", corners),
                              ("Count", "FLOAT", count)):
        field.capture_items.new(sort, name)
        n.group.links.new(value, field.inputs[name])
    held = {item.name: field.outputs[item.name] for item in field.capture_items}
    points = n.out("GeometryNodeMeshToPoints", [("Mesh", field.outputs["Geometry"]), ("Selection", shown)], mode="FACES")
    copies = n.add("GeometryNodeDuplicateElements", [("Geometry", points), ("Amount", held["Count"])], domain="POINT")
    # A seed takes whole numbers: 16 for each fiber of a face.
    mine = whole("MULTIPLY", copies.outputs["Duplicate Index"], 16)
    chance = lambda k, low=0.0, high=1.0: random(whole("ADD", mine, k), held["Number"], low, high)

    # Its root: a spot of the face, or of one half of a face of four corners.
    half = n.logic("AND", n.compare(held["Corners"], 3, "GREATER_THAN", "INT"), n.compare(chance(1), 0.5, "GREATER_THAN"))
    skip = n.out("GeometryNodeSwitch", [("Switch", half), ("False", 1), ("True", 2)], input_type="INT")
    corner = [held["First"], whole("ADD", held["First"], skip), whole("ADD", held["First"], whole("ADD", skip, 1))]
    root = n.math("SQRT", chance(2))
    part = chance(3)
    shares = [n.math("SUBTRACT", 1.0, root), n.times(root, n.math("SUBTRACT", 1.0, part)), n.times(root, part)]

    def there(values):
        return functools.reduce(lambda a, b: n.vector("ADD", a, b), (n.scaled(v, share) for v, share in zip(values, shares)))

    places = [sample(position, c) for c in corner]
    up = n.vector("NORMALIZE", there([sample(normal, c) for c in corner]))
    on_map = there([sample(map_, c) for c in corner])
    ahead = n.vector("NORMALIZE", n.vector("SUBTRACT", places[1], places[0]))
    aside = n.vector("NORMALIZE", n.vector("CROSS_PRODUCT", up, ahead))
    turn = chance(4, -np.pi, np.pi)
    way = n.vector("ADD", n.scaled(ahead, n.math("COSINE", turn)), n.scaled(aside, n.math("SINE", turn)))
    # Most are short, and a few long ones stand out.
    long_ = n.math("ADD", 0.3, n.times(1.3, n.math("POWER", chance(5), 2.0)))
    long_ = n.times(n.times(long_, _LONG), n.math("ADD", 1.0, n.times(1.8, n.number(n.compare(chance(6), _STRAY, "LESS_THAN")))))
    lift = n.times(2.0 * _LIFT, n.times(chance(7), chance(8, 0.35, 1.0)))
    phase, wind = chance(9, 0.0, 2.0 * np.pi), chance(10, 2.5, 8.0)
    fiber = n.group.nodes.new("GeometryNodeCaptureAttribute")
    fiber.domain = "POINT"
    n.group.links.new(copies.outputs["Geometry"], fiber.inputs["Geometry"])
    values = {"Root": ("VECTOR", there(places)), "Up": ("VECTOR", up), "Way": ("VECTOR", way), "Map": ("VECTOR", on_map), "Long": ("FLOAT", long_),
              "Lift": ("FLOAT", lift), "Phase": ("FLOAT", phase), "Wind": ("FLOAT", wind), "Pale": ("FLOAT", chance(11)),
              "Of": ("FLOAT", held["Kind"]), "Fiber": ("INT", index)}
    for name, (sort, value) in values.items():
        fiber.capture_items.new(sort, name)
        n.group.links.new(value, fiber.inputs[name])
    own = {name: fiber.outputs[name] for name in values}

    # Each becomes a curve of a few points: it leaves the cloth at its lift, leans over and winds.
    steps = n.add("GeometryNodeDuplicateElements", [("Geometry", fiber.outputs["Geometry"]), ("Amount", _POINTS)], domain="POINT")
    step = steps.outputs["Duplicate Index"]
    along = n.math("DIVIDE", step, _POINTS - 1.0)
    lean = n.times(along, n.math("SUBTRACT", 1.0, n.times(0.35, along)))
    out = n.math("SUBTRACT", n.times(n.times(own["Long"], n.math("SINE", own["Lift"])), lean), 2.0 * _THICK)
    on = n.times(n.times(own["Long"], n.math("COSINE", own["Lift"])), along)
    wide = n.times(n.times(own["Long"], 0.35 * _CURL), along)
    angle = n.math("ADD", own["Phase"], n.times(own["Wind"], along))
    out = n.math("ADD", out, n.times(n.times(wide, 0.6), n.math("ABSOLUTE", n.math("COSINE", angle))))
    place = n.vector("ADD", own["Root"], n.vector("ADD", n.scaled(own["Up"], out), n.vector("ADD", n.scaled(own["Way"], on), n.scaled(
        n.vector("CROSS_PRODUCT", own["Up"], own["Way"]), n.times(wide, n.math("SINE", angle))))))
    shape = n.out("GeometryNodeSetPosition", [("Geometry", steps.outputs["Geometry"]), ("Position", place)])
    # Thicker, the fewer there are, and thin at the end.
    thick = n.times(0.5 * _THICK / np.sqrt(crowd), n.math("SUBTRACT", 1.0, n.times(0.75, n.times(along, along))))
    shape = n.store(shape, "ppf_fuzz_thick", thick, "FLOAT", "POINT")
    shape = n.out("GeometryNodePointsToCurves", [("Points", shape), ("Curve Group ID", own["Fiber"]), ("Weight", step)])
    shape = n.out("GeometryNodeSetCurveRadius", [("Curve", shape), ("Radius", n.named("ppf_fuzz_thick", "FLOAT"))])
    shape = n.store(shape, uv, own["Map"], "FLOAT2", "CURVE")
    shape = n.store(shape, _LOOSE, own["Pale"], "FLOAT", "CURVE")
    for k, (_material, hair) in enumerate(kinds):
        of = n.compare(n.math("ABSOLUTE", n.math("SUBTRACT", own["Of"], k + 1.0)), 0.5, "LESS_THAN")
        shape = n.out("GeometryNodeSetMaterial", [("Geometry", shape), ("Selection", of), ("Material", hair)])
    n.group.links.new(shape, end.inputs[0])
    return n.group


def _shown_color(material):
    """The socket of the color *material* shows: that of the shader linked to its output,
    or of the first shader behind that has one. None when it has no nodes."""
    tree = material.node_tree
    output = tree.get_output_node("CYCLES") if tree else None
    ahead, looked = [output.inputs["Surface"]] if output else [], set()
    while ahead:
        socket = ahead.pop(0)
        for link in socket.links:
            node = link.from_node
            if node in looked:
                continue
            looked.add(node)
            found = node.inputs.get("Base Color") or (node.inputs.get("Color") if node.type.startswith("BSDF") else None)
            if found is not None:
                return found
            ahead += [each for each in node.inputs if each.type == "SHADER" or node.type == "REROUTE"]
    return None


def _fiber_material(material):
    """A copy of *material* for its fibers: the same color, lit through from behind. A fiber
    is so thin that light goes through it almost white: dark cloth shows a pale edge against the
    light by that. Wool lets much of the light pass on, so a fiber casts half a shade, or fuzz would make a
    cloth darker."""
    own = material.copy()
    own.name = f"{NAME} {material.name}"
    own[MARK] = own[finished_ops.MARK] = True
    own.use_fake_user = False
    tree, color = own.node_tree, _shown_color(own)
    add, link = tree.nodes.new, tree.links.new
    tone, pale = add("ShaderNodeMath"), add("ShaderNodeAttribute")
    pale.attribute_name = _LOOSE
    tone.operation = "MULTIPLY_ADD"
    link(pale.outputs["Fac"], tone.inputs[0])
    tone.inputs[1].default_value, tone.inputs[2].default_value = 1.1, 0.45
    shade = add("ShaderNodeVectorMath")
    shade.operation = "SCALE"
    if color is None:
        shade.inputs[0].default_value = material.diffuse_color[:3]
    elif color.is_linked:
        link(color.links[0].from_socket, shade.inputs[0])
    else:
        shade.inputs[0].default_value = color.default_value[:3]
    link(tone.outputs[0], shade.inputs["Scale"])
    dull, through, clear = add("ShaderNodeBsdfDiffuse"), add("ShaderNodeBsdfTranslucent"), add("ShaderNodeBsdfTransparent")
    both, passed, shiny, thin = (add("ShaderNodeMixShader") for _ in range(4))
    light, less = add("ShaderNodeLightPath"), add("ShaderNodeMath")
    straight, gloss = add("ShaderNodeBsdfHair"), add("ShaderNodeBsdfHair")
    for shader, which in ((straight, "Transmission"), (gloss, "Reflection")):
        shader.component = which
        shader.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        shader.inputs["RoughnessU"].default_value = shader.inputs["RoughnessV"].default_value = _ROUGH
    passed.inputs[0].default_value, shiny.inputs[0].default_value = _CLEAR, _GLOSS
    both.inputs[0].default_value = 0.45
    less.operation, less.inputs[1].default_value = "MULTIPLY", 0.5
    for shader, socket in ((dull, both.inputs[1]), (through, both.inputs[2]), (both, passed.inputs[1]), (straight, passed.inputs[2]), (passed, shiny.inputs[1]), (gloss, shiny.inputs[2]), (shiny, thin.inputs[1]), (clear, thin.inputs[2])):
        link(shader.outputs[0], socket)
    for shader in (dull, through):
        link(shade.outputs[0], shader.inputs["Color"])
    link(light.outputs["Is Shadow Ray"], less.inputs[0])
    link(less.outputs[0], thin.inputs[0])
    for node in [node for node in tree.nodes if node.type == "OUTPUT_MATERIAL"]:
        tree.nodes.remove(node)
    link(thin.outputs[0], add("ShaderNodeOutputMaterial").inputs["Surface"])
    return own


def missing(view) -> str:
    """Why *view* has no fibers though its look asks for them, or ""."""
    return iface_("No fuzz: the cloth needs a material and a UV map") if view.ppf_finished.fuzz > 0.0 and fibers(view) is None else ""


def remove(view) -> None:
    """Remove the fibers of *view*, with the materials made for them. None: those
    of views that were deleted by hand."""
    for hair in [obj for obj in bpy.data.objects if obj.get(MARK) and obj.parent == view]:
        data, group = hair.data, hair.modifiers[NAME].node_group if NAME in hair.modifiers else None
        bpy.data.objects.remove(hair)
        if data.users == 0:
            bpy.data.hair_curves.remove(data)
        if group is not None and group.users == 0:
            bpy.data.node_groups.remove(group)
    for material in [m for m in bpy.data.materials if m.get(MARK) and m.users == 0]:
        bpy.data.materials.remove(material)


def grow(scene, view) -> None:
    """Give *view* fibers as its look says, made anew: the materials, the camera or the size of
    the picture may have changed. 0 leaves none."""
    look = view.ppf_finished
    remove(view)
    if look.fuzz <= 0.0:
        return
    mesh = view.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    not_outer = {look.lining, look.edge}
    shown = [m.original for m in mesh.materials if m is not None and m.original not in not_outer]
    layer = next((each for each in mesh.uv_layers if each.active_render), None)
    if not shown or layer is None:
        return
    # How much cloth the map shows on one unit: the middle over the faces.
    corners = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", corners)
    ends = loop_vertex_indices(mesh)
    points, flat = np.empty(3 * len(mesh.vertices), dtype=np.float32), np.empty(2 * len(mesh.loops), dtype=np.float32)
    mesh.vertices.foreach_get("co", points)
    layer.uv.foreach_get("vector", flat)
    points, flat = points.reshape(-1, 3), flat.reshape(-1, 2)
    real = np.linalg.norm(points[ends[corners + 1]] - points[ends[corners]], axis=1)
    drawn = np.linalg.norm(flat[corners + 1] - flat[corners], axis=1)
    good = (real > 1e-7) & (drawn > 1e-9)
    if not good.any():
        return
    crowd = min(1.0, max(_PIXEL / _pixel(scene, view), _LEAST))
    kinds = [(material, _fiber_material(material)) for material in dict.fromkeys(shown)]
    group = _nodes(view, kinds, layer.name, float(np.median(drawn[good] / real[good])), crowd)
    group.nodes[NAME].outputs[0].default_value = look.fuzz
    hair = bpy.data.objects.new(f"{view.name} {NAME}", bpy.data.hair_curves.new(f"{view.name} {NAME}"))
    hair[MARK] = True
    hair.parent = view
    hair.hide_select = True
    hair.hide_viewport = True              # for the render: millions of curves would stop playback
    for collection in view.users_collection:
        collection.objects.link(hair)
    hair.modifiers.new(NAME, "NODES").node_group = group
    # Object Info reads a view that is hidden too, so its fibers are hidden with it.
    driver = hair.driver_add("hide_render").driver
    driver.type = "SUM"
    source = driver.variables.new()
    source.targets[0].id, source.targets[0].data_path = view, "hide_render"


def follow(scene, view) -> None:
    """Show the fibers of *view* as its look says. Others only when there were none: how
    many stand is settled when the finished view is made."""
    hair, much = fibers(view), view.ppf_finished.fuzz
    if hair is None or much <= 0.0 or hair.modifiers[NAME].node_group is None:
        grow(scene, view)
    else:
        finished_ops.put(hair.modifiers[NAME].node_group.nodes[NAME].outputs[0], default_value=much)
