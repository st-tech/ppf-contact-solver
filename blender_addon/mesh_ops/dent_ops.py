# File: mesh_ops/dent_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Where rows of stitches draw the cloth in, for the materials of the finished
# view. One image holds the furrows of all rows of the file (``core.dents``), and
# the view tells each face where its place in it is. Any material shows them that
# has the shader group "Stitch Dents" before its Normal: a normal goes in, and
# comes out with the furrows. The group belongs to the user's materials, so only
# what is inside it is written here.

import hashlib

import bpy  # pyright: ignore
import numpy as np

from ..core import dents, stitches
from ..models.groups import member_index
from . import fasten_ops, finished_ops

NAME = "Stitch Dents"
MARK = "ppf_stitch_dents"
# On the corners of the faces of the view: how the pattern maps to the image, as
# shift and scale, for each UV map the pieces have; and the place in the image.
_MAP, PLACE = "ppf_dent_map", "ppf_dent_place"
# What the group reads of the look, and the custom property of the view that holds it.
_LOOK = {"handmade": "ppf_look_handmade", "stitch_dents": "ppf_look_stitch_dents"}


@member_index()
def maps_of(scene, pieces, joined) -> list:
    """The name on the view of the pattern of each of *pieces*. *joined*: the name
    the view has for the UV map that renders."""
    names = [fasten_ops.pattern_name(scene, piece) for piece in pieces]
    return [joined if name == finished_ops._render_uv(piece) else name for name, piece in zip(names, pieces)]


def tell_map(n, shape, value, k):
    """Give a piece of the view its shift and scale *value*, 0 until :func:`paint`
    sets them. *k*: which of the UV maps of the view it reads."""
    return n.store(shape, f"{_MAP}_{k}", value, "FLOAT_VECTOR", "CORNER")


def place_nodes(names):
    """The group that tells each corner its place in the image, on the finished
    cloth, where the UV map is that of the smooth surface. *names*: the UV maps."""
    n = finished_ops._Nodes("Finished View Stitch Dents")
    whole = n.socket("INPUT").outputs[0]
    end = n.socket("OUTPUT")
    place = None
    for k, name in enumerate(names):
        # A piece that reads another UV map has the scale 0 here, and adds nothing.
        x, y, scale = n.add("ShaderNodeSeparateXYZ", [(0, n.named(f"{_MAP}_{k}", "FLOAT_VECTOR"))]).outputs
        shift = n.out("ShaderNodeCombineXYZ", [("X", x), ("Y", y)])
        here = n.vector("ADD", n.scaled(n.named(name, "FLOAT_VECTOR"), scale), shift)
        place = here if place is None else n.vector("ADD", place, here)
    n.group.links.new(n.store(whole, PLACE, place, "FLOAT2", "CORNER"), end.inputs[0])
    return n.group


def tell_look(view) -> None:
    """Write what the group reads of the look onto *view* as custom properties. A Blender
    without the add-on, as on a render farm, knows those, but not the look's own settings."""
    for setting, name in _LOOK.items():
        value = getattr(view.ppf_finished, setting)
        if view.get(name) != value:
            view[name] = value


def _groups() -> list:
    return [group for group in bpy.data.node_groups if group.bl_idname == "ShaderNodeTree" and group.library is None
            and (group.get(MARK) or group.name == NAME)]


def _write_group(group, image) -> None:
    """Fill *group*, whose two sockets stay. Without an *image* the normal goes through."""
    kinds = {item.in_out for item in group.interface.items_tree if item.item_type == "SOCKET"}
    for in_out in ("INPUT", "OUTPUT"):
        if in_out not in kinds:
            group.interface.new_socket("Normal", in_out=in_out, socket_type="NodeSocketVector").hide_value = True
    group[MARK] = True
    group.nodes.clear()

    def add(kind, inputs=(), **settings):
        node = group.nodes.new(kind)
        for key, value in settings.items():
            setattr(node, key, value)
        for key, value in inputs:
            if isinstance(value, bpy.types.NodeSocket):
                group.links.new(value, node.inputs[key])
            else:
                node.inputs[key].default_value = value
        return node

    def math(operation, a, b, **settings):
        return add("ShaderNodeMath", [(0, a), (1, b)], operation=operation, **settings).outputs[0]

    end = add("NodeGroupOutput")
    given = add("NodeGroupInput").outputs[0]
    # An input nothing is linked to is no direction: the way of the surface, then.
    none = math("LESS_THAN", add("ShaderNodeVectorMath", [(0, given)], operation="LENGTH").outputs["Value"], 0.5)
    own = add("ShaderNodeVectorMath", [(0, add("ShaderNodeNewGeometry").outputs["Normal"]), ("Scale", none)], operation="SCALE")
    normal = add("ShaderNodeVectorMath", [(0, given), (1, own.outputs[0])], operation="ADD").outputs[0]
    if image is not None:
        place = add("ShaderNodeAttribute", attribute_name=PLACE)
        painted = add("ShaderNodeTexImage", [("Vector", place.outputs["Vector"])], interpolation="Cubic", extension="EXTEND")
        painted.image = image
        colors = add("ShaderNodeSeparateColor", [(0, painted.outputs["Color"])]).outputs
        # The look is read from the view itself, so its sliders need no new image.
        look = [add("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name=name).outputs["Fac"] for name in _LOOK.values()]
        twice = math("MULTIPLY", look[0], 2.0)
        first = math("MINIMUM", twice, 1.0)
        second = math("SUBTRACT", twice, 1.0, use_clamp=True)
        half = math("ADD", math("MULTIPLY", colors[0], math("SUBTRACT", 1.0, first)), math("MULTIPLY", colors[1], first))
        depth = math("ADD", math("MULTIPLY", half, math("SUBTRACT", 1.0, second)), math("MULTIPLY", colors[2], second))
        normal = add("ShaderNodeBump", [("Strength", 1.0), ("Distance", dents.DEEPEST), ("Height", math("MULTIPLY", depth, look[1])),
                                        ("Normal", normal)], invert=True).outputs[0]
    group.links.new(normal, end.inputs[0])


def _ends(scene, obj, piece):
    """``(M, 2, 2)`` for each of ``dents.HANDS``: where the stitches of the row *obj*
    begin and end on the pattern, in meters. None when it is no row any more."""
    mesh = obj.data
    if len(mesh.vertices) == 0 or len(mesh.vertices) % stitches.POINTS or (
            tuple(fasten_ops.setting(obj, "Per Unit")[:2]) != (1.0, 1.0) or not fasten_ops.setting(obj, "Bend")):
        return None
    rest, move = np.empty((2, 3 * len(mesh.vertices)), dtype=np.float32)
    move[:] = 0.0
    mesh.vertices.foreach_get("co", rest)
    fasten_ops._tell_by_hand(scene, obj, piece)
    if fasten_ops.BY_HAND in mesh.attributes:
        mesh.attributes[fasten_ops.BY_HAND].data.foreach_get("vector", move)
    turn = fasten_ops.setting(obj, "Turn")
    way = np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    per_unit = fasten_ops.pattern_per_meter(scene, piece)
    out = []
    for hand in dents.HANDS:
        rings = (rest + hand * move).reshape(-1, stitches.POINTS, 3)[..., :2].astype(np.float64)
        rings = rings.reshape(len(rings), len(stitches.ACROSS), -1, 2).mean(axis=2)[:, [0, -1]]
        out.append((rings @ way + np.array(fasten_ops.setting(obj, "At")[:2])) / per_unit)
    return out


def _corners(scene, piece) -> np.ndarray:
    """The two corners of the pattern of *piece*, in meters."""
    uv = fasten_ops._pattern(scene, piece)[1] / fasten_ops.pattern_per_meter(scene, piece)
    return np.stack([uv.min(axis=0), uv.max(axis=0)])


def _rows() -> tuple:
    """``(views, rows, scenes)`` of the file: every finished view with its scene, of each
    piece they show that has rows the ends of its stitches, one entry for each of
    ``dents.HANDS``, and the scene it is in."""
    from .stitch_ops import MARK as ROW

    views, rows, owner = [], {}, {}
    for scene in bpy.data.scenes:
        shown = set()
        for view in finished_ops.finished_views(scene):
            if view.library is None and "Sew" in view.modifiers and NAME in view.modifiers:
                views.append((scene, view))
                shown.update(finished_ops._pieces_of(view))
        for obj, piece in fasten_ops.fastened(scene) if shown else ():
            if piece in shown and ROW in obj:
                ends = _ends(scene, obj, piece)
                if ends is not None:
                    rows.setdefault(piece, []).append(ends)
                    owner[piece] = scene
    return views, {piece: [np.concatenate(hand) for hand in zip(*each)] for piece, each in rows.items()}, owner


def paint() -> None:
    """Paint the rows of every finished view of the file and tell the views where, if a
    material uses the group. Nothing is painted that has not changed. Without rows, or
    without such a material, the image goes and the group lets the normal through. A
    file with rows gets the group, for the user to put into a material."""
    groups = _groups()
    if not groups and _rows()[1]:
        groups = [bpy.data.node_groups.new(NAME, "ShaderNodeTree")]
        groups[0].use_fake_user = True
        _write_group(groups[0], None)
    image = next((each for each in bpy.data.images if each.get(MARK)), None)
    used = any(group.users > group.use_fake_user for group in groups)
    if not used and image is None:
        return
    views, rows, owner = _rows()
    if not used:
        rows = {}
    for _scene, view in views:                   # without a map the step would only slow playback
        step = view.modifiers[NAME]
        if step.show_viewport != bool(rows):
            step.show_viewport = step.show_render = bool(rows)
    if not rows:
        for group in groups:
            _write_group(group, None)
        if image is not None:
            bpy.data.images.remove(image)
        return
    pieces = sorted(rows, key=lambda piece: piece.name)
    # Room for the whole piece, or the rest of it would read the rows of another.
    pixel, side, rectangles = dents.layout([
        np.concatenate([_corners(owner[piece], piece), *(hand.reshape(-1, 2) for hand in rows[piece])]) for piece in pieces])
    told = hashlib.sha256(repr((side, pixel)).encode())
    for piece in pieces:
        for hand in rows[piece]:
            told.update(np.float32(hand).tobytes())
    if image is None or image[MARK] != told.hexdigest() or tuple(image.size) != (side, side):
        picture = np.zeros((side, side, 4), dtype=np.float32)
        picture[..., 3] = 1.0
        for piece, rectangle in zip(pieces, rectangles):
            dents.paint(picture, rectangle, pixel, [dents.segments(hand) for hand in rows[piece]])
        if image is not None:
            bpy.data.images.remove(image)
        image = bpy.data.images.new(NAME, side, side, is_data=True)
        image.pixels.foreach_set(picture.ravel())
        image.pack()
        image[MARK] = told.hexdigest()
    for _scene, view in views:
        tell_look(view)
    for group in groups:
        # A group of an older version read the settings of the add-on.
        reads = {node.attribute_name for node in group.nodes if node.bl_idname == "ShaderNodeAttribute"}
        if not reads.issuperset(_LOOK.values()) or not any(
                node.bl_idname == "ShaderNodeTexImage" and node.image == image for node in group.nodes):
            _write_group(group, image)
    places = {}
    for piece, (low, _size, (left, bottom)) in zip(pieces, rectangles):
        shift = (np.array([left, bottom]) - low / pixel) / side
        places[piece] = shift, 1.0 / (pixel * side)
    with member_index():
        for scene, view in views:
            nodes = {node.name: node for node in view.modifiers["Sew"].node_group.nodes}
            for k, piece in enumerate(obj for obj, *_counts in finished_ops._viewed(view)):
                value = (0.0, 0.0, 0.0)
                if piece in places:
                    (x, y), scale = places[piece]
                    value = float(x), float(y), scale / fasten_ops.pattern_per_meter(scene, piece)
                old = nodes.get(f"Dents Piece {k}")         # of a view of an older version
                held, name = (old, "vector") if old is not None else (nodes[f"Piece {k}"].inputs[finished_ops.DENTS], "default_value")
                if tuple(getattr(held, name)) != tuple(np.float32(value).tolist()):
                    setattr(held, name, value)
