# File: mesh_ops/fasten_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Fasten: a trimming, such as a button or a buckle, that goes where the cloth
# goes. It is drawn on the cloth and takes no part in the simulation.
#
# The place is a point of the pattern, so it holds when the piece gets a new
# mesh. One node group does it for every trimming of a file, and the settings
# are the inputs of its modifier: they are saved, undone and keyframed by
# Blender itself, and nothing has to run on a frame change.
#
# A rigid trimming rests on the cloth like a plate. Rings of points over its
# footprint give the way it faces, and it lies on the highest of them, so
# that a small fold does not swallow it. One that bends lays each of its points
# on the cloth instead, as a print or a row of stitches does.
#
# A piece without a UV map that is made flat is its own pattern. It is kept in an
# attribute, not in a UV map: that would change the cloth and ask for a new run.

import math
import zlib
from contextlib import contextmanager

import bpy  # pyright: ignore
import numpy as np

from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore
from bpy_extras import view3d_utils  # pyright: ignore
from mathutils.interpolate import poly_3d_calc  # pyright: ignore

from ..core import edit_sync, fasten_across, selection
from ..core import seam as seam_math
from ..core.availability import refuse_when_unavailable
from ..core.numpy_mesh_utils import edge_vertex_indices, loop_edge_indices, loop_vertex_indices
from ..core.op_reports import told
from ..core.pattern import corner_uvs, touches
from ..core.selection import active_object
from ..core.stepped import BUDGET, Job, Runner, drain, lent
from ..core.stepped_op import SteppedOperator, history_moves
from ..core.utils import FASTENED_MARK as MARK
from ..core.utils import SIMULATED_TRIM_KEY as KEY
from ..core.utils import FINISHED_VIEW_MARK, attach_modal
from ..i18n.text import iface_
from ..ui.dynamics.utils import dialog_target_changed
from ..models.enum_props import EnumProperty
from . import carry_ops, finished_ops, highlight, seam_ops

NAME = "Fasten"
KINDS = {"MESH", "CURVE", "SURFACE", "FONT"}
_RING = 12
_VERSION = 18       # of the node group
_NEXT = 3           # pieces a bent trimming can go on to
_FLUSH = 0.00025    # how far over its piece's edge a thread still lies on that piece, in meters
FLAT = "ppf_flat_pattern"
BY_HAND = "ppf_by_hand"        # how far each point of a row of stitches moves when sewn by hand
# How far a round button sewn on by hand is turned about its middle, and tilted.
_ASKEW = np.radians([18.0, 5.0, 5.0]) * 2.0
# The inputs of the modifier, and the kind of each.
_INPUTS = (
    ("Piece", "Object"), ("Pattern", "String"), ("At", "Vector"), ("Per Unit", "Vector"),
    ("Middle", "Vector"), ("Half Size", "Vector"), ("Lift", "Float"), ("Turn", "Float"),
    ("Inside", "Bool"), ("Flip", "Bool"), ("Bend", "Bool"), ("View", "Object"), ("Thickness", "Float"), ("Reach", "Float"),
    ("Handmade", "Float"), ("Askew", "Vector"),
) + tuple((f"{name} {k}", kind) for k in range(1, _NEXT + 1) for name, kind in (
    # A piece sewn to this one, and how its pattern lies against this one.
    ("Next", "Object"), ("Next Pattern", "String"), ("Next Angle", "Float"), ("Next Scale", "Vector"),
    ("Next Shift", "Vector"), ("Next Way", "Float")))
_HINTS = {
    "At": "Where on the pattern, in its UV map",
    "Per Unit": "Pattern lengths per length of cloth. Y is negative where the pattern is mirrored",
    "Lift": "How far above the cloth",
    "Turn": "Turn about the way the cloth faces",
    "Inside": "On the back of the faces",
    "Flip": "Turn the faces round, for a drawing seen from its back",
    "Bend": "Lay every point on the cloth. Off, the object stays rigid",
    "Handmade": "How much it looks sewn on by hand",
}


def _fasten_nodes():
    """The one node group. A group of an older version is not reused."""
    return drain(_fasten_nodes_steps())


def _fasten_nodes_steps():
    """Steps of :func:`_fasten_nodes`. The group is known by its mark once it is whole,
    and one given up is taken away."""
    for group in bpy.data.node_groups:
        if group.get(MARK) == _VERSION and group.library is None:
            return group
    moves = history_moves()
    n = finished_ops._Nodes(NAME)
    del n.group[FINISHED_VIEW_MARK]
    try:
        yield from _fill_nodes(n)
    except BaseException:
        if history_moves() == moves:            # else it is gone with an undo or another file
            bpy.data.node_groups.remove(n.group)
        raise
    n.group[MARK] = _VERSION
    return n.group


def _drop_unused_nodes():
    """Take the node group away when nothing came to use it."""
    for group in list(bpy.data.node_groups):
        if group.get(MARK) == _VERSION and group.library is None and group.users == 0:
            bpy.data.node_groups.remove(group)


def _fill_nodes(n):
    """Steps that put the nodes into the empty group *n*."""
    n.group.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for name, kind in _INPUTS:
        socket = n.group.interface.new_socket(name, in_out="INPUT", socket_type=f"NodeSocket{kind}")
        socket.description = _HINTS.get(name, "")
        if name == "Turn":
            socket.subtype = "ANGLE"
        elif name == "Lift":
            socket.subtype = "DISTANCE"
        socket.hide_in_modifier = name not in ("At", "Lift", "Turn")
    yield
    given = n.group.nodes.new("NodeGroupInput").outputs
    end = n.socket("OUTPUT")

    def vector(operation, *values, out="Vector"):
        return n.add("ShaderNodeVectorMath", list(enumerate(values)), operation=operation).outputs[out]

    def scaled(value, factor):
        return n.out("ShaderNodeVectorMath", [(0, value), ("Scale", factor)], operation="SCALE")

    def turned(value, angle):
        return n.out("ShaderNodeVectorRotate", [("Vector", value), ("Angle", angle)], rotation_type="Z_AXIS")

    # The piece laid out flat: each face at its place in the pattern, on its
    # own, with where it is now and the way it faces.
    def vector_op(operation, a, b):
        return n.add("ShaderNodeVectorMath", [(0, a), (1, b)], operation=operation).outputs["Vector"]

    def laid_out(piece, map_name, place=None, sign=None):
        """*piece* laid out as its pattern, with where each of its points is
        and the way it faces. *place* moves the pattern points, *sign* turns
        the way round."""
        source = n.add("GeometryNodeObjectInfo", [("Object", piece)], transform_space="ORIGINAL")
        world = source.outputs["Transform"]
        here = n.out("FunctionNodeTransformPoint", [("Vector", n.out("GeometryNodeInputPosition")), ("Transform", world)])
        # A normal turns with the inverse of the matrix, transposed.
        faces = n.add("GeometryNodeInputNormal").outputs["Normal"]
        back = n.add("FunctionNodeInvertMatrix", [("Matrix", world)]).outputs["Matrix"]
        faces = vector("NORMALIZE", n.out("FunctionNodeTransformDirection", [
            ("Direction", faces), ("Transform", n.out("FunctionNodeTransposeMatrix", [("Matrix", back)]))]))
        if sign is not None:
            faces = scaled(faces, sign)
        flat = n.store(source.outputs["Geometry"], "at", here, "FLOAT_VECTOR", "POINT")
        flat = n.store(flat, "way", faces, "FLOAT_VECTOR", "POINT")
        flat = n.out("GeometryNodeSplitEdges", [("Mesh", flat)])
        pattern = n.out("GeometryNodeInputNamedAttribute", [("Name", map_name)], data_type="FLOAT_VECTOR")
        if place is not None:
            pattern = place(pattern)
        flat = n.store(flat, "spot", pattern, "FLOAT_VECTOR", "POINT")
        return n.out("GeometryNodeSetPosition", [("Geometry", flat), ("Position", n.named("spot", "FLOAT_VECTOR"))])


    own = laid_out(given["Piece"], given["Pattern"])
    parts = [own]
    for k in range(1, _NEXT + 1):
        def place(spot, k=k):
            turned_spot = turned(vector_op("MULTIPLY", spot, given[f"Next Scale {k}"]), given[f"Next Angle {k}"])
            laid = vector_op("ADD", turned_spot, given[f"Next Shift {k}"])
            # The cloth goes on under a pocket, and there both have the same place in the
            # pattern. A little deeper, it counts only where the piece itself ends, and a
            # thread drawn flush with a pocket's edge stays on the pocket.
            deeper = n.times(n.add("ShaderNodeSeparateXYZ", [(0, given["Per Unit"])]).outputs[0], _FLUSH + 1e-6 * k)
            return vector_op("ADD", laid, n.out("ShaderNodeCombineXYZ", [(2, deeper)]))
        yield
        parts.append(laid_out(given[f"Next {k}"], given[f"Next Pattern {k}"], place, given[f"Next Way {k}"]))
    yield
    flat = n.add("GeometryNodeJoinGeometry").outputs[0].node
    for part in parts:
        n.group.links.new(part, flat.inputs[0])
    flat = flat.outputs[0]
    side = n.out("GeometryNodeSwitch", [("Switch", given["Inside"]), ("False", 1.0), ("True", -1.0)], input_type="FLOAT")
    view = n.add("GeometryNodeObjectInfo", [("Object", given["View"])], transform_space="ORIGINAL").outputs["Geometry"]

    def close_by(places):
        """The faces of the finished view round all *places*, once without the one
        side of the cloth and once without the other, and how far they count. To search through the
        whole garment costs Blender a tree of all its faces, for every object and
        frame. No face within reach is left out: a corner of it is no further than
        that and the longest edge, and the view only divides the faces of the piece."""
        ends = n.add("GeometryNodeInputMeshEdgeVertices").outputs
        longest = n.add("GeometryNodeAttributeStatistic", [
            ("Geometry", flat), ("Attribute", n.add("ShaderNodeVectorMath", [
                (k, n.out("GeometryNodeFieldAtIndex", [("Index", ends[f"Vertex Index {k + 1}"]), ("Value", n.named("at", "FLOAT_VECTOR"))],
                          data_type="FLOAT_VECTOR", domain="POINT")) for k in (0, 1)], operation="DISTANCE").outputs["Value"])],
            data_type="FLOAT", domain="EDGE").outputs["Max"]
        # Smoothing draws a sharp fold in by up to about a fifth of its cells.
        reach = n.math("ADD", given["Reach"], n.times(longest, 0.3))
        room = n.math("ADD", reach, longest)
        room = n.out("ShaderNodeCombineXYZ", [(k, room) for k in range(3)])
        box = n.add("GeometryNodeAttributeStatistic", [("Geometry", given["Geometry"]), ("Attribute", places)],
                    data_type="FLOAT_VECTOR", domain="POINT").outputs
        here = n.out("GeometryNodeInputPosition")
        inside = n.logic("AND", n.compare(here, vector("SUBTRACT", box["Min"], room), "GREATER_EQUAL", "VECTOR"),
                         n.compare(here, vector("ADD", box["Max"], room), "LESS_EQUAL", "VECTOR"))
        near = n.add("GeometryNodeSeparateGeometry", [("Geometry", view), ("Selection", inside)], domain="FACE").outputs[0]
        return [n.add("GeometryNodeSeparateGeometry", [("Geometry", near), (
            "Selection", n.compare(n.named(finished_ops.SIDE, "INT"), k, "NOT_EQUAL", "INT"))], domain="FACE").outputs[0] for k in (2, 1)], reach

    def on_cloth(offset, finished=False):
        """``(place, way it faces, distance off the pattern)`` of the cloth at
        *offset* from the spot, in lengths of cloth. Off the edge it is the
        nearest place that is on the pattern. With *finished* it is the place on
        the surface of the finished view, which costs Blender a search through
        all its faces for each object, so a rigid one does without."""
        spot = vector("ADD", given["At"], vector("MULTIPLY", turned(offset, given["Turn"]), given["Per Unit"]))

        def read(name):
            return n.out("GeometryNodeSampleNearestSurface", [
                ("Mesh", flat), ("Value", n.named(name, "FLOAT_VECTOR")), ("Sample Position", spot)], data_type="FLOAT_VECTOR")
        way = scaled(vector("NORMALIZE", read("way")), side)
        # The finished surface is smoother than the piece and has a thickness.
        # Its nearest place to the outer side of the cloth is on that side.
        outer = vector("ADD", read("at"), scaled(way, n.times(given["Thickness"], 0.5)))
        off = vector("DISTANCE", read("spot"), spot, out="Value")
        if not finished:
            return outer, way, off
        # In a sharp fold the smooth cloth is further from the piece than it is thick,
        # and its back is nearer. So each side is asked, and the nearer of those that face
        # this way counts.
        spots, far = [], []
        sides, reach = close_by(outer)
        for mesh in sides:
            spot, faces = (n.add("GeometryNodeSampleNearestSurface", [("Mesh", mesh), ("Value", value), ("Sample Position", outer)],
                                 data_type="FLOAT_VECTOR").outputs
                           for value in (n.out("GeometryNodeInputPosition"), n.add("GeometryNodeInputNormal").outputs["Normal"]))
            spots.append(spot)
            # Cloth without a thickness is one surface, for both of its sides.
            fits = n.logic("OR", n.compare(vector("DOT_PRODUCT", faces["Value"], way, out="Value"), 0.0, "GREATER_THAN"),
                           n.compare(given["Thickness"], 0.0, "LESS_EQUAL"))
            fits = n.logic("AND", spot["Is Valid"], fits)
            far.append(n.out("GeometryNodeSwitch", [("Switch", fits), ("False", 1e6), (
                "True", vector("DISTANCE", spot["Value"], outer, out="Value"))], input_type="FLOAT"))
        back = n.compare(far[1], far[0], "LESS_THAN")
        found = n.out("GeometryNodeSwitch", [("Switch", back), ("False", spots[0]["Value"]), ("True", spots[1]["Value"])], input_type="VECTOR")
        shown = n.compare(n.math("MINIMUM", *far), reach, "LESS_THAN")
        place = n.out("GeometryNodeSwitch", [("Switch", shown), ("False", outer), ("True", found)], input_type="VECTOR")
        return place, way, off

    itself = n.add("GeometryNodeObjectInfo", [("Object", n.out("GeometryNodeSelfObject"))], transform_space="ORIGINAL")
    size = n.out("FunctionNodeCombineTransform", [("Scale", itself.outputs["Scale"])])
    to_self = n.add("FunctionNodeInvertMatrix", [("Matrix", itself.outputs["Transform"])]).outputs["Matrix"]
    whole = given["Geometry"]

    yield
    # Rigid: a plate the size of the footprint, three rings of points, so that
    # a fold between its middle and its rim is felt too.
    def calc(operation, *values):
        return n.out("ShaderNodeMath", list(enumerate(values)), operation=operation)
    index = n.out("GeometryNodeInputIndex")
    ring = calc("FLOOR", calc("DIVIDE", index, float(_RING)))
    angle = calc("MULTIPLY", calc("ADD", index, calc("DIVIDE", ring, 3.0)), 2.0 * math.pi / _RING)
    spoke = calc("SUBTRACT", 1.0, calc("DIVIDE", ring, 3.0))
    plate = n.out("GeometryNodeMeshLine", [("Count", 3 * _RING)])
    plate = n.out("GeometryNodeSetPosition", [("Geometry", plate), ("Position", n.out("ShaderNodeCombineXYZ", [
        (0, calc("MULTIPLY", spoke, calc("COSINE", angle))), (1, calc("MULTIPLY", spoke, calc("SINE", angle)))]))])
    offset = vector("ADD", given["Middle"], vector("MULTIPLY", n.out("GeometryNodeInputPosition"), given["Half Size"]))
    yield
    place, way, _off = on_cloth(offset)
    yield
    plate = n.store(plate, "x", n.out("ShaderNodeSeparateXYZ", [(0, n.out("GeometryNodeInputPosition"))]), "FLOAT", "POINT")
    plate = n.store(plate, "place", place, "FLOAT_VECTOR", "POINT")
    plate = n.store(plate, "way", way, "FLOAT_VECTOR", "POINT")
    place = n.named("place", "FLOAT_VECTOR")

    def over_plate(value, result, kind="FLOAT_VECTOR"):
        return n.add("GeometryNodeAttributeStatistic", [("Geometry", plate), ("Attribute", value)],
                     data_type=kind, domain="POINT").outputs[result]
    yield
    up = vector("NORMALIZE", over_plate(n.named("way", "FLOAT_VECTOR"), "Mean"))
    along = over_plate(scaled(place, n.named("x", "FLOAT")), "Mean")
    centre, _way, _off = on_cloth((0.0, 0.0, 0.0))
    yield
    # As a single value: the centre does not change over the plate.
    single = n.out("GeometryNodeSampleIndex", [
        ("Geometry", n.out("GeometryNodeMeshLine", [("Count", 1)])), ("Value", centre), ("Index", 0)],
        data_type="FLOAT_VECTOR", domain="POINT")
    above = over_plate(vector("DOT_PRODUCT", vector("SUBTRACT", place, single), up, out="Value"), "Max", "FLOAT")
    # It rests on its back, wherever its origin is.
    back = n.out("ShaderNodeSeparateXYZ", [(0, given["Middle"])])
    low = next(s for s in back.node.outputs if s.name == "Z")
    height = calc("SUBTRACT", calc("ADD", above, given["Lift"]), low)
    turn = n.out("FunctionNodeAxesToRotation", [("Primary Axis", up), ("Secondary Axis", along)],
                 primary_axis="Z", secondary_axis="X")
    frame = n.out("FunctionNodeCombineTransform", [
        ("Translation", vector("ADD", single, scaled(up, height))), ("Rotation", turn)])
    move = n.out("FunctionNodeMatrixMultiply", [(0, frame), (1, size)])
    move = n.out("FunctionNodeMatrixMultiply", [(0, to_self), (1, move)])
    yield
    # Sewn on by hand: turned about its middle, and tilted, one side of it off the cloth.
    askew = n.add("ShaderNodeSeparateXYZ", [(0, scaled(given["Askew"], given["Handmade"]))]).outputs
    askance = n.out("ShaderNodeVectorRotate", [("Vector", n.out("GeometryNodeInputPosition")), ("Center", given["Middle"]), ("Angle", askew[0])],
                rotation_type="Z_AXIS")
    askance = n.out("ShaderNodeVectorRotate", [("Vector", askance), ("Center", given["Middle"]), (
        "Rotation", n.out("ShaderNodeCombineXYZ", [(0, askew[1]), (1, askew[2])]))], rotation_type="EULER_XYZ")
    tilt = n.math("SQRT", n.math("ADD", n.times(askew[1], askew[1]), n.times(askew[2], askew[2])))
    clear = n.times(n.math("SINE", tilt), n.add("ShaderNodeSeparateXYZ", [(0, given["Half Size"])]).outputs[0])
    askance = vector("ADD", askance, n.out("ShaderNodeCombineXYZ", [(2, clear)]))
    rigid = n.out("GeometryNodeSetPosition", [("Geometry", whole), ("Position", n.out("FunctionNodeTransformPoint", [
        ("Vector", askance), ("Transform", move)]))])

    yield
    # Bent: every point on its own. What hangs over the edge is left out.
    drawn = vector("ADD", n.out("GeometryNodeInputPosition"), scaled(n.named(BY_HAND, "FLOAT_VECTOR"), given["Handmade"]))
    drawn = n.out("FunctionNodeTransformPoint", [("Vector", drawn), ("Transform", size)])
    split = n.add("ShaderNodeSeparateXYZ", [(0, drawn)]).outputs
    place, way, off = on_cloth(n.out("ShaderNodeCombineXYZ", [(0, split[0]), (1, split[1])]), finished=True)
    yield
    height = n.out("ShaderNodeMath", [(0, split[2]), (1, given["Lift"])], operation="ADD")
    place = n.out("FunctionNodeTransformPoint", [
        ("Vector", vector("ADD", place, scaled(way, height))), ("Transform", to_self)])
    beyond = n.out("ShaderNodeSeparateXYZ", [(0, given["Per Unit"])])
    bent = n.store(whole, "ppf_off_cloth", n.compare(off, n.times(beyond, 1e-3), "GREATER_THAN"), "BOOLEAN", "POINT")
    bent = n.out("GeometryNodeSetPosition", [("Geometry", bent), ("Position", place)])
    bent = n.out("GeometryNodeDeleteGeometry", [("Geometry", bent), ("Selection", n.named("ppf_off_cloth", "BOOLEAN"))])
    bent = n.out("GeometryNodeSwitch", [("Switch", given["Flip"]), ("False", bent), (
        "True", n.out("GeometryNodeFlipFaces", [("Mesh", bent)]))], input_type="GEOMETRY")

    done = n.out("GeometryNodeSwitch", [("Switch", given["Bend"]), ("False", rigid), ("True", bent)], input_type="GEOMETRY")
    there = n.compare(n.add("GeometryNodeAttributeDomainSize", [("Geometry", own)], component="MESH").outputs["Face Count"],
                      0, "GREATER_THAN", "INT")
    # Without the piece it is where it was made.
    done = n.out("GeometryNodeSwitch", [("Switch", there), ("False", whole), ("True", done)], input_type="GEOMETRY")
    n.group.links.new(done, end.inputs[0])


def modifier(obj):
    """The modifier that fastens *obj*, or None."""
    return next((m for m in obj.modifiers if m.type == "NODES" and m.node_group is not None and MARK in m.node_group), None)


def place_of(obj, name) -> tuple:
    """``(owner, path)`` of the setting *name* of what fastens *obj*, for a
    panel to draw. Blender 5.2 keeps it in a property of the modifier, older
    ones on the modifier itself."""
    mod = modifier(obj)
    key = next(item.identifier for item in mod.node_group.interface.items_tree
               if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name == name)
    inputs = getattr(getattr(mod, "properties", None), "inputs", None)
    return (mod, f'["{key}"]') if inputs is None else (getattr(inputs, key), "value")


def setting(obj, name):
    """The setting *name* of what fastens *obj*, a vector as a tuple."""
    owner, path = place_of(obj, name)
    value = owner.value if path == "value" else owner[path[2:-2]]
    return tuple(value) if dict(_INPUTS)[name] == "Vector" else value


def _set(obj, values) -> None:
    changed = False
    for name, value in values.items():
        owner, path = place_of(obj, name)
        if setting(obj, name) == value:
            continue
        changed = True
        if path == "value":
            owner.value = value
        else:
            owner[path[2:-2]] = value
    if changed:
        obj.update_tag()


def fastened(scene) -> list:
    """Every fastened object of *scene*, with its piece, None for one that was
    deleted."""
    return [(obj, setting(obj, "Piece")) for obj in scene.objects if modifier(obj) is not None]


def _laid_flat(piece):
    """Each vertex of *piece* on the plane it is made in, in the size it has,
    or None when it is not made flat with all its faces looking one way."""
    mesh = piece.data
    mesh.calc_loop_triangles()
    co, tri = np.empty(3 * len(mesh.vertices), dtype=np.float32), np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
    mesh.vertices.foreach_get("co", co)
    mesh.loop_triangles.foreach_get("vertices", tri)
    co = co.reshape(-1, 3).astype(np.float64) * np.array(piece.matrix_world.to_scale())
    a, b, c = (co[tri.reshape(-1, 3)[:, k]] for k in range(3))
    ways = np.cross(b - a, c - a)
    total = ways.sum(axis=0)
    size = np.linalg.norm(total)
    if size <= 0.0 or size < 0.999 * np.linalg.norm(ways, axis=1).sum():
        return None
    up = total / size
    # The object's own axes, so that a new mesh of the piece lies the same.
    along = np.eye(3)[0 if abs(up[0]) < 0.9 else 1]
    along -= up * (up @ along)
    along /= np.linalg.norm(along)
    if np.ptp(co @ up) > 1e-3 * np.ptp(co, axis=0).max():
        return None
    return np.stack([co @ along, co @ np.cross(up, along)], axis=1)


def _pattern(scene, piece) -> tuple:
    """``(name, place of each face corner)`` of the pattern of *piece*: the UV
    map of its group, else the one that renders, else the piece itself when it
    is made flat."""
    edit_sync.sync(piece)
    settings, mesh = seam_ops.pattern_settings(scene, piece), piece.data
    name = (settings[0] if settings else "") or finished_ops._render_uv(piece)
    if mesh.uv_layers.get(name) is not None:
        return name, corner_uvs(piece, name)
    flat = _laid_flat(piece) if not mesh.uv_layers else None
    if flat is None:
        raise ValueError(iface_("'{name}' has no UV map to say where on it. Unwrap it flat first").format(name=piece.name))
    with edit_sync.edited_mesh(piece) as mesh:
        return FLAT, flat[loop_vertex_indices(mesh)].astype(np.float32)


def pattern_name(scene, piece) -> str:
    """The name of the UV map :func:`_pattern` reads, without reading it."""
    settings = seam_ops.pattern_settings(scene, piece)
    name = (settings[0] if settings else "") or finished_ops._render_uv(piece)
    return name if piece.data.uv_layers.get(name) is not None else FLAT


def has_pattern(piece) -> bool:
    """Whether *piece* has a UV map, or is made flat and is its own pattern."""
    return bool(piece.data.uv_layers) or _laid_flat(piece) is not None


def _keep_flat(piece) -> None:
    """Write the pattern of a *piece* without a UV map where the nodes read it."""
    mesh = piece.data
    flat = np.zeros((len(mesh.vertices), 3), dtype=np.float32)
    flat[:, :2] = _laid_flat(piece)
    held = mesh.attributes.get(FLAT)
    if held is not None:
        was = np.empty(flat.size, dtype=np.float32)
        held.data.foreach_get("vector", was)
        if np.array_equal(was, flat.ravel()):
            return
    if mesh.library is not None or mesh.override_library is not None or piece.mode == "EDIT":
        raise ValueError(iface_(
            "'{name}' has no UV map, and its flat shape cannot be kept while it is linked or in Edit Mode"
        ).format(name=piece.name))
    if held is None:
        held = mesh.attributes.new(FLAT, "FLOAT_VECTOR", "POINT")
    held.data.foreach_set("vector", flat.ravel())
    mesh.update_tag()


# What was read of each piece since the outermost :func:`reads_once`.
_read: list = [None]


@contextmanager
def reads_once(kept=None):
    """The mesh of a piece is read once inside this, for work that changes no piece. *kept* is
    what was read before, and is added to."""
    if _read[0] is not None:
        yield
        return
    _read[0] = {} if kept is None else kept
    try:
        yield
    finally:
        _read[0] = None


def read_once(piece, what, make):
    """``make()``, kept as *what* of *piece* inside :func:`reads_once`."""
    if _read[0] is None:
        return make()
    if (piece, what) not in _read[0]:
        _read[0][piece, what] = make()
    return _read[0][piece, what]


def _triangles(scene, piece) -> tuple:
    """``(uv of each triangle's corners, places of them in the world, UV map)``
    of the mesh of *piece*. The arrays are not to be written to."""
    return read_once(piece, "triangles", lambda: _triangles_now(scene, piece))


def _triangles_now(scene, piece) -> tuple:
    uv, name = _laid_triangles(scene, piece)
    mesh = piece.data
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    vertex = _triangle_corners(piece)[1]
    world = np.array(piece.matrix_world)
    co = co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
    return uv, co[vertex].astype(np.float64), name


def _laid_triangles(scene, piece) -> tuple:
    """``(uv of each triangle's corners, UV map)`` of the mesh of *piece*."""
    return read_once(piece, "laid", lambda: _laid_triangles_now(scene, piece))


def _laid_triangles_now(scene, piece) -> tuple:
    if piece.type != "MESH" or not piece.data.polygons:
        raise ValueError(f"'{piece.name}' has no faces to fasten to")
    name, uv = _pattern(scene, piece)
    piece.data.calc_loop_triangles()
    return uv[_triangle_corners(piece)[0]].astype(np.float64), name


def _triangle_corners(piece) -> tuple:
    """``(face corners, vertices)`` of each triangle of *piece*, which Blender has cut
    into triangles (``calc_loop_triangles``)."""
    return read_once(piece, "corners", lambda: _triangle_corners_now(piece))


def _triangle_corners_now(piece) -> tuple:
    mesh = piece.data
    corner = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("loops", corner)
    with edit_sync.edited_mesh(piece) as shown:
        vertex = loop_vertex_indices(shown)[corner]
    return corner.reshape(-1, 3), vertex.reshape(-1, 3)


def ready_steps(scene, piece, *reads):
    """Steps that do ahead what takes long of fastening something new to *piece*, so that the
    fastening itself is one short step. It runs inside the block they return. *reads* are what
    the caller reads of the piece itself, each a function that keeps it (:func:`read_once`)."""
    side = yield from _outside_or_why(scene, piece)
    yield
    kept = {(piece, "outside"): side}
    for read in (lambda: _triangles(scene, piece), lambda: pattern_per_meter(scene, piece), *reads):
        with reads_once(kept):
            try:
                read()
            except ValueError:                  # said by the fastening
                break
        yield
    yield from _fasten_nodes_steps()
    return _ready(kept)


@contextmanager
def _ready(kept):
    try:
        with reads_once(kept), lent():          # what fastens refuses to write under a run, this one too
            yield
    finally:
        _drop_unused_nodes()                    # refused


def _faces_outside(scene, piece) -> bool:
    """Whether the faces of *piece* look out of its garment. Those of a piece
    that is sewn to nothing do."""
    out, why = read_once(piece, "outside", lambda: drain(_outside_or_why(scene, piece)))
    if why is not None:
        raise why
    return out


def _outside_or_why(scene, piece):
    """Steps that give ``(_faces_outside, None)``, or ``(None, the ValueError it raises)``."""
    try:
        return (yield from _faces_outside_steps(scene, piece)), None
    except ValueError as exc:
        return None, exc


def _faces_outside_steps(scene, piece):
    """Steps of :func:`_faces_outside`."""
    names = finished_ops.sewn_garment(scene, [piece])
    if piece.name not in names:
        return True
    yield
    seams = yield from finished_ops._joined_seams_steps(scene, set(names))
    if piece.name not in seams["objects"]:
        return True
    # The cloth goes on across a seam, but what is folded back there lies on the
    # rest, and its other side looks out.
    yield
    turned = seams["turned"] ^ seams["folded_back"]
    return finished_ops._faces_out(list(seams["objects"].values()), turned) != (piece.name in turned)


def _footprint(obj) -> tuple:
    """``(middle, half size)`` of *obj* as it is made, in the size it has. Its z
    is the way it faces: the middle is its back there."""
    if obj.type == "MESH" and not _shaped(obj):
        co = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
        obj.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
    else:
        co = np.array(obj.bound_box)
    if not len(co):
        raise ValueError(f"'{obj.name}' is empty")
    scale = np.abs(np.array(obj.matrix_world.to_scale()))
    low, high = co.min(axis=0) * scale, co.max(axis=0) * scale
    middle, half = (low + high) / 2, np.maximum((high - low) / 2, 1e-6)
    middle[2], half[2] = low[2], 0.0
    return middle, half


def _shaped(obj) -> bool:
    """Whether another modifier gives *obj* its shape."""
    return any(MARK not in (getattr(m, "node_group", None) or ()) for m in obj.modifiers)


def _simulated(scene, obj) -> bool:
    from ..core.uuid_registry import get_object_uuid
    from ..models.groups import iterate_active_object_groups

    uid = get_object_uuid(obj)
    return bool(uid) and any(a.uuid == uid for g in iterate_active_object_groups(scene) for a in g.assigned_objects)


def _refuse_children(obj) -> None:
    """What fastens *obj* moves its geometry, not the object, so its children
    would stay behind."""
    if obj.children:
        raise ValueError(iface_("'{name}' has child objects, which would stay behind. Join them into it first").format(name=obj.name))


def _refuse(scene, obj, piece, resew=False) -> None:
    if obj is piece:
        raise ValueError("An object cannot be fastened to itself")
    if obj.type not in KINDS:
        raise ValueError(f"'{obj.name}' has no surface to fasten")
    for one in (obj, piece):
        if one.get(FINISHED_VIEW_MARK):
            raise ValueError(f"'{one.name}' is the finished view. Name the piece itself")
    if obj.library is not None or obj.override_library is not None:
        raise ValueError(f"'{obj.name}' is from another .blend file")
    if modifier(piece) is not None:
        raise ValueError(f"'{piece.name}' is fastened itself")
    _refuse_children(obj)
    if not resew and _simulated(scene, obj):
        raise ValueError(f"'{obj.name}' is simulated. Take it out of its group first")


def _spot(scene, vertex, piece) -> tuple:
    """Where the pattern of *piece* has *vertex*."""
    mesh = piece.data
    if not 0 <= vertex < len(mesh.vertices):
        raise ValueError(f"'{piece.name}' has no vertex {vertex}")
    with edit_sync.edited_mesh(piece) as shown:
        of = loop_vertex_indices(shown)
    found = np.flatnonzero(of == vertex)
    if not len(found):
        raise ValueError(f"Vertex {vertex} of '{piece.name}' is on no face")
    return tuple(map(float, _pattern(scene, piece)[1][int(found[0])]))


def _drawn_at(obj, uv) -> np.ndarray:
    """A place inside the pattern *uv* under *obj*, which is drawn on it: the middle of
    the triangle that lies under it and is nearest to its own middle."""
    middle, half = (x[:2] for x in _footprint(obj))
    under = np.nonzero(touches(uv, middle, half))[0]
    if len(under) == 0:
        raise ValueError(f"'{obj.name}' is not drawn on the pattern: its x and y are the u and v of the piece")
    centres = uv[under].mean(axis=1)
    return centres[np.argmin(np.linalg.norm(centres - middle, axis=1))]


def pattern_per_meter(scene, piece, read=None) -> float:
    """Lengths of the pattern of *piece* per meter of its cloth. *read* is what
    :func:`_triangles` gives, for a caller that has it."""
    return read_once(piece, "per meter", lambda: _per_meter_now(scene, piece, read))


def _per_meter_now(scene, piece, read) -> float:
    settings = seam_ops.pattern_settings(scene, piece)
    if settings:
        return 1.0 / settings[1]
    uv, co, _name = read or _triangles(scene, piece)
    sides = uv[:, 1:] - uv[:, :1]
    drawn = np.abs(sides[:, 0, 0] * sides[:, 1, 1] - sides[:, 0, 1] * sides[:, 1, 0]).sum()
    cloth = np.linalg.norm(np.cross(co[:, 1] - co[:, 0], co[:, 2] - co[:, 0]), axis=1).sum()
    if cloth <= 0.0 or drawn <= 0.0:
        raise ValueError(iface_("The faces of '{name}' have no area").format(name=piece.name))
    return float(np.sqrt(drawn / cloth))


def _sewn_to(scene, piece):
    """``(neighbour, own side, its side)`` of each seam of *piece* the cloth goes
    on over: the chain positions tied, as ``(vertex, vertex, fraction)`` on each.
    What is folded back at a seam lies on the piece and is not beyond its edge."""
    from ..core.uuid_registry import get_object_uuid
    from ..models.groups import get_addon_data

    uid = get_object_uuid(piece)
    for pair in get_addon_data(scene).state.merge_pairs:
        if uid not in (pair.object_a_uuid, pair.object_b_uuid):
            continue
        seams = seam_ops.read_seams(pair)
        source, target = seam_ops.pair_roles(scene, pair)
        if not seams or source is None or source == target:
            continue
        cuts = seam_ops._piece_arrays(scene, source)[1], seam_ops._piece_arrays(scene, target)[1]
        for seam in seams:
            if finished_ops._folds_back(pair.weld, seam):
                continue
            a, b = seam["a"], seam["b"][::-1] if seam["reverse"] else seam["b"]
            if max(a) >= len(cuts[0]) or max(b) >= len(cuts[1]):
                continue
            last = len(b) - 1
            notches = [(i, last - j if seam["reverse"] else j) for i, j in seam["notches"]]
            i, k, t = seam_math.match(cuts[0][a], cuts[1][b], notches, ease=seam["ease"],
                                      power=seam["ease_power"], at=seam.get("at"))
            on_a = [(a[v], a[v], 0.0) for v in i]
            on_b = [(b[v], b[v + 1], float(w)) for v, w in zip(k, t)]
            if source == piece:
                yield target, on_a, on_b
            else:
                yield source, on_b, on_a


def _by_vertex(scene, piece):
    """``(pattern map, corners (T, 3, 2), place per vertex, way into the piece
    per vertex, pattern lengths per length of cloth)`` of *piece*."""
    read = uv, _co, name = _triangles(scene, piece)
    corner = _triangle_corners(piece)[1].ravel()
    place = np.zeros((len(piece.data.vertices), 2))
    place[corner] = uv.reshape(-1, 2)
    into, count = np.zeros_like(place), np.zeros(len(place))
    np.add.at(into, corner, np.repeat(uv.mean(axis=1), 3, axis=0))
    np.add.at(count, corner, 1.0)
    into = into / np.maximum(count, 1.0)[:, None] - place
    return name, uv, place, into, pattern_per_meter(scene, piece, read)


def _winding(tri) -> bool:
    """Whether the triangles *tri* ``(T, 3, 2)`` run anticlockwise, by area."""
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    return float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()) >= 0.0


def _within(piece, side) -> bool:
    """Whether the points *side* of *piece* are sewn away from its edge, as those
    under a patch are."""
    with edit_sync.edited_mesh(piece) as mesh:
        edges, corner = edge_vertex_indices(mesh), loop_edge_indices(mesh)
    rim = np.zeros(len(piece.data.vertices), dtype=bool)
    rim[edges[np.bincount(corner, minlength=len(edges)) == 1]] = True
    return 2 * sum(bool(rim[i] and rim[j]) for i, j, _w in side) < len(side)


def _looks(piece, side):
    """The ways *piece* faces at its points *side* now, in the world."""
    normals = np.empty(3 * len(piece.data.vertices), dtype=np.float32)
    piece.data.vertices.foreach_get("normal", normals)
    normals = normals.reshape(-1, 3) @ np.linalg.inv(np.array(piece.matrix_world)[:3, :3])
    return np.array([normals[i] * (1 - w) + normals[j] * w for i, j, w in side])


def _on_next(scene, piece, spots, own_uv, mine):
    """The neighbours of *piece* the points *spots* of its pattern reach over
    a seam, the one with the most first: each ``(piece, map, angle, scale,
    shift, covered)``."""
    beyond = ~fasten_across.inside(spots, own_uv)
    if not beyond.any():
        return []
    _name, _uv, place, into, per_unit = mine
    middle = spots.mean(axis=0)
    reach = 2.0 * float(np.linalg.norm(spots - middle, axis=1).max())
    found = {}
    for other, own_side, their_side in _sewn_to(scene, piece):
        name, uv, their_place, their_into, their_per = _by_vertex(scene, other)
        scale = per_unit / their_per
        at = lambda side, values: np.array([values[i] * (1 - w) + values[j] * w for i, j, w in side])
        own, theirs = at(own_side, place), at(their_side, their_place) * scale
        away = np.linalg.norm(own - middle, axis=1)
        # A curved seam fits one turn only where the trimming is.
        near = np.argsort(away)[:max(4, int((away <= reach).sum()))]
        if len(near) < 2:
            continue
        mirrored = None
        if _within(other, their_side):
            # The patch and the cloth under it, each as it runs round on its pattern.
            alike = float((_looks(piece, own_side)[near] * _looks(other, their_side)[near]).sum()) >= 0.0
            mirrored = (_winding(own_uv) == _winding(uv)) != alike
        angle, mirror, shift = fasten_across.lay_against(
            own[near], theirs[near], at(own_side, into)[near], at(their_side, their_into)[near], mirrored)
        tri = fasten_across.laid(uv.reshape(-1, 2), angle, mirror, scale, shift).reshape(-1, 3, 2)
        covered = fasten_across.inside(spots, tri) & beyond
        if covered.sum() > found.get(other.name, (None,) * 5 + (np.zeros(0),))[5].sum():
            # Faces that run the same way round on the pattern, laid like
            # this, look the same way across the seam.
            way = 1.0 if _winding(tri) == _winding(own_uv) else -1.0
            found[other.name] = (other, name, angle, (scale, scale * mirror), shift, covered, way)
    return sorted(found.values(), key=lambda f: -int(f[5].sum()))[:_NEXT]


def fasten(scene, obj, piece, at=None, lift=None, turn=None, inside=None, bend=None, back=None, resew=False) -> dict:
    """Fasten *obj* to *piece* at a vertex or a ``(u, v)`` of its pattern. The
    object's z axis faces away from the cloth. A rigid one rests on its back,
    one that bends has z = 0 on the cloth. *lift* is the height above that and *turn* an angle about that axis, 0 when x
    runs along u. *inside* is the side towards the body; *back*, when given,
    says instead whether it is the back of the faces. With *bend* every point
    lies on the cloth. Without *at* an object already on *piece* keeps its
    place, and a new one that bends is drawn on the pattern itself: its x and
    y are u and v. Any other setting that is None stays as it is, or is off at first. Raises
    ValueError and changes nothing when refused. *resew* is for a simulated
    trimming that ``trim_ops`` places anew, which is still in its group."""
    seam_ops._require_writable(scene)
    _refuse(scene, obj, piece, resew)
    held = modifier(obj)
    bends = bool(bend) if bend is not None or held is None else bool(setting(obj, "Bend"))
    drawn = False
    if at is None and held is not None and setting(obj, "Piece") == piece:
        # One drawn on the pattern is at its origin, in the pattern's lengths.
        drawn = (bool(setting(obj, "Bend")) and tuple(setting(obj, "At")[:2]) == (0.0, 0.0)
                 and tuple(setting(obj, "Per Unit")[:2]) == (1.0, 1.0))
        if not drawn:
            at = tuple(setting(obj, "At")[:2])
    elif at is None:
        drawn = True
    if drawn and not bends:
        raise ValueError("Say where on the piece. Only an object that bends can be drawn on the pattern itself")
    read = uv, _co, name = _triangles(scene, piece)
    vertex = isinstance(at, (int, np.integer))
    if drawn:
        at = _drawn_at(obj, uv)
    spot = np.array(_spot(scene, int(at), piece) if vertex else at, dtype=np.float64)
    sides = uv[:, 1:] - uv[:, :1]
    area = sides[:, 0, 0] * sides[:, 1, 1] - sides[:, 0, 1] * sides[:, 1, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        off = spot - uv[:, 0]
        b = (off[:, 0] * sides[:, 1, 1] - off[:, 1] * sides[:, 1, 0]) / area
        c = (sides[:, 0, 0] * off[:, 1] - sides[:, 0, 1] * off[:, 0]) / area
    within = np.nan_to_num(np.minimum(np.minimum(b, c), 1.0 - b - c), nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
    face = int(np.argmax(within))
    if within[face] < -1e-3:
        raise ValueError(f"({spot[0]:g}, {spot[1]:g}) is not on the pattern of '{piece.name}'")
    per_unit = pattern_per_meter(scene, piece, read)
    mod = modifier(obj)
    if mod is not None and mod.node_group.get(MARK) != _VERSION:
        mod = _renew(obj)
    if back is None:
        if inside is None and mod is not None and setting(obj, "Piece") == piece:
            back = setting(obj, "Inside")
        else:
            back = _faces_outside(scene, piece) == bool(inside)
    if obj.type != "MESH" or _shaped(obj):
        if mod is not None:
            mod.show_viewport = False           # its size is read as it is made
        bpy.context.view_layer.update()
    if name == FLAT:
        _keep_flat(piece)
    middle, half = _footprint(obj)
    if mod is None:
        mod = obj.modifiers.new(NAME, "NODES")
        mod.node_group = _fasten_nodes()
        mod.show_group_selector = False
    mod.show_viewport = mod.show_render = True
    mirrored = (area[face] < 0.0) != bool(back)
    if drawn:
        spot, per_unit = np.zeros(2), 1.0
    values = {
        "Piece": piece, "Pattern": name, "At": (*map(float, spot), 0.0),
        "Per Unit": (per_unit, -per_unit if mirrored and not drawn else per_unit, 0.0),
        "Flip": bool(mirrored and drawn),
        "Middle": tuple(map(float, middle)), "Half Size": tuple(map(float, half)), "Inside": bool(back)}
    for key, value, kind in (("Lift", lift, float), ("Turn", turn, float), ("Bend", bend, bool)):
        if value is not None:
            values[key] = kind(value)
    _set(obj, values)
    off = _set_next(scene, obj, piece, uv)
    follow_view(scene)
    return {**described(obj), "off_cloth": off}


def _renew(obj):
    """Give *obj* the node group of this version, keeping its settings."""
    mod = modifier(obj)
    group = mod.node_group
    held = {item.name for item in group.interface.items_tree
            if item.item_type == "SOCKET" and item.in_out == "INPUT"}
    was = {name: setting(obj, name) for name, _kind in _INPUTS if name in held}
    mod.node_group = _fasten_nodes()
    _set(obj, was)
    return mod


def _set_next(scene, obj, piece, own_uv) -> int:
    """Set the pieces a bent *obj* goes on to over a seam of *piece*. Returns
    how many of its points are on no cloth, and so are not drawn."""
    none = {}
    for k in range(1, _NEXT + 1):
        none.update({f"Next {k}": None, f"Next Pattern {k}": "", f"Next Angle {k}": 0.0,
                     f"Next Scale {k}": (1.0, 1.0, 0.0), f"Next Shift {k}": (0.0, 0.0, 0.0), f"Next Way {k}": 1.0})
    if not setting(obj, "Bend"):
        _set(obj, none)
        return 0
    at, per = np.array(setting(obj, "At")[:2]), np.array(setting(obj, "Per Unit")[:2])
    turn = setting(obj, "Turn")
    c, s = math.cos(turn), math.sin(turn)
    scale = np.array(obj.matrix_world.to_scale())[:2]

    def drawn_places(xy):
        return at + (xy @ np.array([[c, s], [-s, c]])) * per

    if obj.type == "MESH":
        co = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
        obj.data.vertices.foreach_get("co", co)
        spots = drawn_places(co.reshape(-1, 3)[:, :2] * scale)
    else:
        middle, half = (np.array(x[:2]) for x in _footprint(obj))
        line = np.linspace(-1.0, 1.0, 33)
        spots = drawn_places(middle + half * np.array([(x, y) for x in line for y in line]))
    beyond = ~fasten_across.inside(spots, own_uv)
    found = _on_next(scene, piece, spots, own_uv, _by_vertex(scene, piece)) if beyond.any() else []
    values = dict(none)
    for k, (other, name, angle, size, shift, covered, way) in enumerate(found, 1):
        if name == FLAT:
            _keep_flat(other)
        values.update({f"Next {k}": other, f"Next Pattern {k}": name, f"Next Angle {k}": float(angle),
                       f"Next Scale {k}": (float(size[0]), float(size[1]), 0.0),
                       f"Next Shift {k}": (float(shift[0]), float(shift[1]), 0.0),
                       f"Next Way {k}": way})
        beyond &= ~covered
    _set(obj, values)
    return int(beyond.sum()) if obj.type == "MESH" else 0


def inside(scene, obj) -> bool:
    """Whether the fastened *obj* sits on the side towards the body."""
    return _faces_outside(scene, setting(obj, "Piece")) == bool(setting(obj, "Inside"))


def described(obj) -> dict:
    """What *obj* is fastened to and how; the turn in degrees."""
    piece = setting(obj, "Piece")
    return {"object": obj.name, "piece": piece.name if piece is not None else "",
            "at": [round(x, 6) for x in setting(obj, "At")[:2]], "uv_map": setting(obj, "Pattern"),
            "lift": round(setting(obj, "Lift"), 6), "turn": round(math.degrees(setting(obj, "Turn")), 4),
            "bend": bool(setting(obj, "Bend")), "across": _across(obj)}


def _across(obj) -> list:
    """The pieces *obj* goes on to over a seam."""
    if modifier(obj).node_group.get(MARK) != _VERSION:
        return []
    found = (setting(obj, f"Next {k}") for k in range(1, _NEXT + 1))
    return [other.name for other in found if other is not None]


def snapshot(obj):
    """What fastens *obj* now, for ``restore``."""
    return {name: setting(obj, name) for name, _kind in _INPUTS} if modifier(obj) is not None else None


def restore(scene, obj, was) -> None:
    """Fasten *obj* as ``snapshot`` found it."""
    if was is None:
        release(obj)
    else:
        _set(obj, was)
        follow_view(scene)


def release(obj) -> bool:
    """Take *obj* off the cloth, back to where it was made. False when it is
    not fastened."""
    mod = modifier(obj)
    if mod is None:
        return False
    group = mod.node_group
    obj.modifiers.remove(mod)
    if group.users == 0 and group.library is None:
        bpy.data.node_groups.remove(group)
    return True


def _round(obj) -> bool:
    """Whether *obj* is round seen from above, as a button: not a buckle or a badge."""
    if obj.type != "MESH" or not obj.data.vertices:
        return False
    co = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
    obj.data.vertices.foreach_get("co", co)
    xy = co.reshape(-1, 3)[:, :2]
    low, high = xy.min(axis=0), xy.max(axis=0)
    half = (high - low) / 2.0
    far = float(np.linalg.norm(xy - (low + high) / 2.0, axis=1).max())
    return float(half.min()) > 0.95 * far > 0.0


def _tell_by_hand(scene, obj, piece) -> None:
    """Keep with *obj* how it differs when it is sewn on by hand. Its name gives the
    seed, so it looks the same on every frame and in every session."""
    from . import stitch_ops

    seed = zlib.crc32(obj.name.encode())
    if stitch_ops.MARK in obj:
        if BY_HAND not in obj.data.attributes:
            stitch_ops.tell_by_hand(scene, obj, piece, seed)
    elif not setting(obj, "Bend") and _round(obj):
        drawn = np.clip(np.random.default_rng(seed).normal(size=3), -1.0, 1.0) * _ASKEW
        _set(obj, {"Askew": tuple(map(float, np.float32(drawn)))})


def follow_view(scene, rest=False) -> None:
    """Let every object that bends lie on the finished view, if its piece is in
    it, and else on the piece. With *rest* they all lie on the piece: an object
    that reads the view makes Blender evaluate it, also while it is hidden."""
    objects = fastened(scene)
    if not objects:
        return
    shown = {piece.name: view for view in finished_ops.finished_views(scene) for piece in finished_ops._pieces_of(view)}
    for obj, piece in objects:
        view = shown.get(piece.name) if piece is not None else None
        on = view is not None
        reads = on and not rest and setting(obj, "Bend")
        by_hand = view.ppf_finished.handmade if on else 0.0
        if (reads or by_hand) and modifier(obj).node_group[MARK] != _VERSION:
            _renew(obj)
        if by_hand:
            _tell_by_hand(scene, obj, piece)
        if modifier(obj).node_group[MARK] == _VERSION:
            _set(obj, {"Handmade": by_hand})
        _set(obj, {"View": view if reads else None, "Thickness": view.ppf_finished.thickness * piece.ppf_tailor.plies if on else 0.0,
                   "Reach": finished_ops.reach_of(scene, [piece]) if reads else 0.0})


def cloth_under(context, obj, origin, direction):
    """``(piece, (u, v), whether it is the back of the faces)`` of the cloth a
    ray meets first, None when it meets none. The finished view and what is
    fastened are looked through."""
    met = cloth_met(context, lambda piece: piece is not obj, origin, direction)
    return None if met is None else met[:3]


def _near_ray(origin, direction) -> set:
    """The objects whose bounding sphere, a little wider than it is, a ray from
    *origin* touches. A mesh outside it cannot be met. Read for all objects at
    once: to ask each one takes longer than the ray does."""
    objects = bpy.data.objects
    boxes, places = np.empty(24 * len(objects), dtype=np.float32), np.empty(16 * len(objects), dtype=np.float32)
    objects.foreach_get("bound_box", boxes)
    objects.foreach_get("matrix_world", places)
    boxes, places = boxes.reshape(-1, 8, 3).astype(np.float64), places.reshape(-1, 4, 4).astype(np.float64)
    corners = boxes @ places[:, :3, :3] + places[:, 3:, :3]     # Blender lists a matrix by columns
    middle = corners.mean(axis=1)
    radius = np.linalg.norm(corners - middle[:, None], axis=2).max(axis=1)
    way = np.array(direction, dtype=np.float64)
    way /= np.linalg.norm(way)
    off = middle - np.array(origin, dtype=np.float64)
    along = off @ way
    aside = np.linalg.norm(off - along[:, None] * way, axis=1)
    reach = 1.01 * radius + 1e-5 * (np.linalg.norm(off, axis=1) + np.linalg.norm(middle, axis=1))
    # A box of no size may be one Blender does not know.
    near = (aside <= reach) & (along >= -reach) | (radius == 0.0)
    return {obj for obj, is_near in zip(objects, near.tolist()) if is_near}


def cloth_met(context, wanted, origin, direction):
    """:func:`cloth_under` among the pieces *wanted* names, with the place and
    the way the faces look there, in the world."""
    graph = context.evaluated_depsgraph_get()
    best = None
    near = _near_ray(origin, direction)
    for piece in context.visible_objects:
        if (piece not in near or piece.type != "MESH" or not wanted(piece) or piece.get(FINISHED_VIEW_MARK) or modifier(piece) is not None
                or not piece.data.polygons):
            continue
        shown = piece.evaluated_get(graph)
        back = shown.matrix_world.inverted_safe()
        start, way = back @ origin, (back.to_3x3() @ direction).normalized()
        found, place, normal, face = shown.ray_cast(start, way)
        if not found:
            continue
        far = (shown.matrix_world @ place - origin).length
        if best is None or far < best[0]:
            best = far, piece, shown, place, normal.dot(way) > 0.0, face, normal
    if best is None:
        return None
    _far, piece, shown, place, inner, face, normal = best
    corners = _pattern(context.scene, piece)[1]
    mesh = shown.data
    if len(corners) != len(mesh.loops):
        raise ValueError(iface_(
            "A modifier of '{name}' changes its faces. Apply it or turn it off"
        ).format(name=piece.name))
    loops = mesh.polygons[face].loop_indices
    weights = poly_3d_calc([mesh.vertices[mesh.loops[k].vertex_index].co for k in loops], place)
    # The weights are single precision and need not add to 1.
    total = sum(weights)
    uv = [sum(w * float(corners[k][axis]) for w, k in zip(weights, loops)) / total for axis in (0, 1)]
    return piece, uv, inner, shown.matrix_world @ place, (back_normal(shown) @ normal).normalized()


def back_normal(shown):
    """What turns a normal of *shown* into the world."""
    return shown.matrix_world.to_3x3().inverted_safe().transposed()


def can_be_fastened(scene, obj) -> bool:
    """Whether *obj* is a trimming: an object with a surface that is not cloth."""
    return (obj is not None and obj.type in KINDS and not obj.get(FINISHED_VIEW_MARK)
            and obj.library is None and obj.override_library is None and not _simulated(scene, obj))


_HOW = "Fasten: click a place on the cloth, Esc leaves"


# [node] fasten, fasten.vertex, fasten.at, fasten.lift, fasten.turn, fasten.inside
# [feature] op:object.tailor_fasten
@refuse_when_unavailable
class OBJECT_OT_TailorFasten(Operator):
    """Click a place on the cloth: the active object, such as a button, sits there on every frame. It is drawn on the cloth and takes no part in the simulation"""

    bl_idname = "object.tailor_fasten"
    bl_label = "Fasten"
    bl_options = {"UNDO"}

    _nodes = None       # the run that makes the node group

    @classmethod
    def poll(cls, context):
        if not can_be_fastened(context.scene, active_object(context)):
            cls.poll_message_set("Select the trimming first: an object that is in no group")
            return False
        return (context.area is not None and context.area.type == "VIEW_3D" and selection.mode(context) == "OBJECT"
                and seam_ops._poll(cls))

    def invoke(self, context, event):
        self._obj, self._area = active_object(context), context.area
        try:
            _refuse_children(self._obj)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self._had_pattern = {o for o in context.visible_objects if o.type == "MESH" and FLAT in o.data.attributes}
        self._was = snapshot(self._obj)
        self._window, self._workspace = context.window, context.workspace
        # At the first use the node group takes long to make, which the first move of the
        # pointer would wait for.
        self._nodes, self._history = Runner(_fasten_nodes_steps(), Job(self.bl_label)), history_moves()
        self._timer = attach_modal(self, context, 0.5 if self._nodes.advance(0.0)[0] else 0.01)
        self._window.cursor_modal_set("EYEDROPPER")
        self._workspace.status_text_set(iface_(_HOW))
        highlight.show(self._area)
        self._show_outline(context, None)
        return {"RUNNING_MODAL"}

    def _show_outline(self, context, piece):
        highlight.outline(context.evaluated_depsgraph_get(), [piece] if piece is not None else [], self._obj,
                          self._area.spaces.active.region_3d)

    def execute(self, context):
        """A script has no pointer; it calls ``solver.fasten``."""
        # [feature] msg:OBJECT_OT_TailorFasten.click_a_place_on_the_cloth
        self.report({"ERROR"}, iface_("Click a place on the cloth"))
        return {"CANCELLED"}

    def _make_nodes(self, budget=BUDGET) -> bool:
        """A slice of the node group. True when it is whole."""
        if history_moves() != self._history:
            raise ReferenceError("an undo took the unfinished node group")
        return self._nodes.advance(budget)[0]

    def _leave(self):
        if self._nodes is not None:
            self._nodes.cancel()
            _drop_unused_nodes()
        bpy.context.window_manager.event_timer_remove(self._timer)
        self._window.cursor_modal_restore()
        self._workspace.status_text_set(None)
        highlight.hide()

    def _put_back(self, context):
        piece = setting(self._obj, "Piece") if modifier(self._obj) is not None else None
        restore(context.scene, self._obj, self._was)
        self._forget_flat(piece)

    def _forget_flat(self, piece):
        """Take the pattern off a piece that was only passed on the way."""
        if piece is not None and piece not in self._had_pattern and FLAT in piece.data.attributes:
            piece.data.attributes.remove(piece.data.attributes[FLAT])

    def _follow(self, context, event) -> bool:
        """Put the object where the pointer is on the cloth."""
        region = next(r for r in self._area.regions if r.type == "WINDOW")
        spot = event.mouse_x - region.x, event.mouse_y - region.y
        if not (0 <= spot[0] < region.width and 0 <= spot[1] < region.height):
            return False
        sight = self._area.spaces.active.region_3d
        found = cloth_under(context, self._obj, view3d_utils.region_2d_to_origin_3d(region, sight, spot),
                            view3d_utils.region_2d_to_vector_3d(region, sight, spot))
        if found is None:
            self._show_outline(context, None)
            return False
        left = setting(self._obj, "Piece") if modifier(self._obj) is not None else None
        fasten(context.scene, self._obj, *found[:2], back=found[2])
        if left is not found[0]:
            self._forget_flat(left)
        self._show_outline(context, found[0])
        return True

    def _hover(self, context, event):
        try:
            self._follow(context, event)
            self._workspace.status_text_set(iface_(_HOW))
        except ValueError as exc:
            self._workspace.status_text_set(iface_(str(exc)))

    def _beside(self, event):
        """Whether the pointer is off the 3D view: over its sidebar, toolbar
        or header, or in another editor."""
        def under(r):
            return r.x <= event.mouse_x < r.x + r.width and r.y <= event.mouse_y < r.y + r.height

        return not under(self._area) or any(
            under(r) for r in self._area.regions if r.type != "WINDOW" and r.width > 1 and r.height > 1)

    def modal(self, context, event):
        try:
            if event.type in {"MOUSEMOVE", "LEFTMOUSE"} and self._beside(event):
                # A press on a button asks for that button, which lights up
                # under the pointer first.
                if event.type == "MOUSEMOVE" or event.value != "PRESS":
                    return {"PASS_THROUGH"}
                self._leave()
                self._put_back(context)
                return {"CANCELLED", "PASS_THROUGH"}
            making = self._nodes is not None and self._nodes.running
            if event.type == "TIMER" and making and self._make_nodes():
                context.window_manager.event_timer_remove(self._timer)
                self._timer = context.window_manager.event_timer_add(0.5, window=self._window)
                if not self._beside(event):
                    self._hover(context, event)
            if event.type == "MOUSEMOVE":
                if not making:
                    self._hover(context, event)
                return {"RUNNING_MODAL"}
            if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
                self._leave()
                self._put_back(context)
                return {"CANCELLED"}
            if event.type == "LEFTMOUSE" and event.value == "PRESS":
                if making:
                    self._make_nodes(math.inf)
                if self._follow(context, event):
                    self._leave()
                    return {"FINISHED"}
                # [feature] msg:OBJECT_OT_TailorFasten.click_a_place_on_the_cloth
                self.report({"WARNING"}, iface_("Click a place on the cloth"))
                return {"RUNNING_MODAL"}
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"RUNNING_MODAL"}
        except (ReferenceError, StopIteration):     # the object or the 3D view is gone
            self._leave()
            return {"CANCELLED"}
        # The view still turns and zooms.
        return {"RUNNING_MODAL"} if event.type in {"LEFTMOUSE", "RIGHTMOUSE", "ESC"} or event.ascii else {"PASS_THROUGH"}

    def cancel(self, context):
        self._leave()


# [node] fasten
# [feature] op:object.tailor_unfasten
@refuse_when_unavailable
class OBJECT_OT_TailorUnfasten(Operator):
    """Take the active object off the cloth, back to where it was made"""

    bl_idname = "object.tailor_unfasten"
    bl_label = "Unfasten"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = active_object(context)
        return (obj is not None and (modifier(obj) is not None or carry_ops.modifier(obj) is not None)
                and seam_ops._poll(cls))

    def execute(self, context):
        obj = active_object(context)
        return {"FINISHED"} if release(obj) or carry_ops.release(obj) else {"CANCELLED"}


# [node] fasten.bend
# [feature] op:object.tailor_fasten_bend
@refuse_when_unavailable
class OBJECT_OT_TailorFastenBend(Operator):
    """Lay every point of the active object on the cloth, as for a print or a row of stitches. Press again to keep it rigid"""

    bl_idname = "object.tailor_fasten_bend"
    bl_label = "Bend with Cloth"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = active_object(context)
        return obj is not None and modifier(obj) is not None and seam_ops._poll(cls)

    def execute(self, context):
        obj = active_object(context)
        _set(obj, {"Bend": not setting(obj, "Bend")})
        follow_view(context.scene)
        return {"FINISHED"}


# [node] fasten.simulate, fasten.material, fasten.tacks, fasten.keep_place
# [feature] op:object.tailor_fasten_simulate
@refuse_when_unavailable
class OBJECT_OT_TailorFastenSimulate(SteppedOperator, Operator):
    """Make the fastened object a rigid body sewn to its cloth, so that it moves with its own weight and touches every layer. Press again to draw it on the cloth only"""

    bl_idname = "object.tailor_fasten_simulate"
    bl_label = "Simulate"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_TailorFastenSimulate.material
    material: EnumProperty(name="Material", description="What it weighs as much as, by its volume", items=(
        ("plastic", "Plastic", "1300 kg per cubic meter"), ("horn", "Horn", "1300 kg per cubic meter"),
        ("corozo", "Corozo", "1350 kg per cubic meter"), ("brass", "Brass", "8500 kg per cubic meter")))  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorFastenSimulate.tacks
    tacks: IntProperty(name="Sewing Points", description="How many points sew it to the cloth", default=4, min=1, max=64)  # pyright: ignore

    # [feature] prop:OBJECT_OT_TailorFastenSimulate.keep_place
    keep_place: BoolProperty(name="Keep Place", description="Leave the object where it is instead of where Fasten draws it", default=False)  # pyright: ignore

    @classmethod
    def poll(cls, context):
        obj = active_object(context)
        return (obj is not None and obj.type == "MESH" and (KEY in obj or modifier(obj) is not None)
                and seam_ops._poll(cls))

    def steps(self, context, job):
        from . import trim_ops

        obj = active_object(context)
        try:
            if KEY in obj and not self.options.is_repeat:
                piece = trim_ops.fastened_before(obj)
                ready = lent() if piece is None else (yield from ready_steps(context.scene, piece))
                with ready:
                    trim_ops.stop(context.scene, obj)
            else:
                piece = setting(obj, "Piece") if modifier(obj) is not None and not self.keep_place else None
                ready = lent() if piece is None else (yield from ready_steps(context.scene, piece))
                with ready:
                    trim_ops.start(context.scene, obj, material=self.material, tacks=self.tacks,
                                   keep_place=self.keep_place)
        except ValueError as exc:
            told(self).report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


# [node] fasten.thread, fasten.thread_as_placed
# [feature] op:object.tailor_trim_thread
@refuse_when_unavailable
class OBJECT_OT_TailorTrimThread(Operator):
    """Say how long the stitches of the simulated trimming are"""

    bl_idname = "object.tailor_trim_thread"
    bl_label = "Thread"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_TailorTrimThread.opened_for
    opened_for: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    # [feature] prop:OBJECT_OT_TailorTrimThread.as_placed
    as_placed: BoolProperty(name="As Placed", description="Each stitch is as long as its point is from the cloth at the start", default=False, options={"SKIP_SAVE"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorTrimThread.length
    length: FloatProperty(name="Length", description="Length of each stitch; 0 draws it as tight as a seam", default=0.0, min=0.0, max=0.1, precision=4, subtype="DISTANCE", options={"SKIP_SAVE"})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        obj = active_object(context)
        return obj is not None and KEY in obj and seam_ops._poll(cls)

    def invoke(self, context, event):
        from . import trim_ops

        thread = trim_ops.held(active_object(context)).get("thread")
        self.as_placed = thread is None
        self.length = thread or 0.0
        self.opened_for = active_object(context).name
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        from . import trim_ops

        if dialog_target_changed(self, active_object(context).name):
            return {"CANCELLED"}
        try:
            trim_ops.set_thread(context.scene, active_object(context), None if self.as_placed else self.length)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


classes = (OBJECT_OT_TailorFasten, OBJECT_OT_TailorFastenBend, OBJECT_OT_TailorFastenSimulate,
           OBJECT_OT_TailorUnfasten, OBJECT_OT_TailorTrimThread)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    highlight.hide()
    from ..ui.dynamics.utils import unregister_classes

    unregister_classes(classes)
