# File: carry_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A drawn part that hangs on a simulated trimming, such as the prong of a
# buckle. It takes no part in the simulation and follows the trimming rigidly.
# A simulation moves the points of a mesh and leaves the object where it is, so
# the frame is read from three of those points.

import bpy  # pyright: ignore
import numpy as np
from mathutils import Matrix  # pyright: ignore

from ..core.utils import CARRIED_MARK as MARK
from ..i18n.text import iface_
from . import finished_ops

NAME = "Carried"
_VERSION = 2        # of the node group
_POINTS = ("A", "B", "C")


def modifier(obj):
    """The modifier that has *obj* carried, or None."""
    return next((m for m in obj.modifiers if m.type == "NODES" and m.node_group is not None and MARK in m.node_group), None)


def _place(mod, name) -> tuple:
    """``(owner, path)`` of the input *name*. Blender 5.2 keeps it in a
    property of the modifier, older ones on the modifier itself."""
    key = next(item.identifier for item in mod.node_group.interface.items_tree
               if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name == name)
    inputs = getattr(getattr(mod, "properties", None), "inputs", None)
    return (mod, f'["{key}"]') if inputs is None else (getattr(inputs, key), "value")


def _set(mod, name, value) -> None:
    owner, path = _place(mod, name)
    if path == "value":
        owner.value = value
    else:
        owner[path[2:-2]] = value


def _nodes():
    found = next((g for g in bpy.data.node_groups if g.get(MARK) == _VERSION and g.library is None), None)
    if found is not None:
        return found
    n = finished_ops._Nodes(NAME)
    del n.group[finished_ops.MARK]
    n.group[MARK] = _VERSION
    n.group.is_modifier = True
    end = n.socket("OUTPUT")
    n.group.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for name, kind in [("Carrier", "Object")] + [(p, "Int") for p in _POINTS] + [(f"Rest {p}", "Vector") for p in _POINTS] + [
            ("Shift", "Vector"), ("Turn", "Vector")]:
        n.group.interface.new_socket(name, in_out="INPUT", socket_type=f"NodeSocket{kind}")
    given = n.group.nodes.new("NodeGroupInput").outputs
    carrier = n.add("GeometryNodeObjectInfo", [("Object", given["Carrier"])], transform_space="ORIGINAL")
    world = carrier.outputs["Transform"]

    def now(point):
        place = n.out("GeometryNodeSampleIndex", [
            ("Geometry", carrier.outputs["Geometry"]), ("Value", n.out("GeometryNodeInputPosition")),
            ("Index", given[point])], data_type="FLOAT_VECTOR", domain="POINT")
        return n.out("FunctionNodeTransformPoint", [("Vector", place), ("Transform", world)])

    def frame(a, b, c):
        turn = n.out("FunctionNodeAxesToRotation", [
            ("Primary Axis", n.vector("SUBTRACT", b, a)), ("Secondary Axis", n.vector("SUBTRACT", c, a))],
            primary_axis="X", secondary_axis="Y")
        return n.out("FunctionNodeCombineTransform", [("Translation", a), ("Rotation", turn)])

    here = frame(*(now(p) for p in _POINTS))
    rest = frame(*(given[f"Rest {p}"] for p in _POINTS))
    back = n.add("FunctionNodeInvertMatrix", [("Matrix", rest)]).outputs["Matrix"]
    move = n.out("FunctionNodeMatrixMultiply", [(0, here), (1, back)])
    itself = n.add("GeometryNodeObjectInfo", [("Object", n.out("GeometryNodeSelfObject"))], transform_space="ORIGINAL")
    own = itself.outputs["Transform"]
    to_self = n.add("FunctionNodeInvertMatrix", [("Matrix", own)]).outputs["Matrix"]
    placed = n.out("FunctionNodeCombineTransform", [
        ("Translation", given["Shift"]), ("Rotation", n.out("FunctionNodeEulerToRotation", [(0, given["Turn"])]))])
    move = n.out("FunctionNodeMatrixMultiply", [(0, move), (1, placed)])
    move = n.out("FunctionNodeMatrixMultiply", [(0, move), (1, own)])
    move = n.out("FunctionNodeMatrixMultiply", [(0, to_self), (1, move)])
    moved = n.out("GeometryNodeSetPosition", [("Geometry", given["Geometry"]), ("Position", n.out(
        "FunctionNodeTransformPoint", [("Vector", n.out("GeometryNodeInputPosition")), ("Transform", move)]))])
    n.group.links.new(moved, end.inputs[0])
    return n.group


def _corners(co) -> list:
    """Three points of *co* well apart and not on one line."""
    a = 0
    b = int(np.argmax(np.linalg.norm(co - co[a], axis=1)))
    off = np.linalg.norm(np.cross(co - co[a], co[b] - co[a]), axis=1)
    return [a, b, int(np.argmax(off))]


def seen(obj) -> np.ndarray:
    """The points of *obj* in the world, as its modifiers show them."""
    bpy.context.view_layer.update()
    shown = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = shown.to_mesh()
    co = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", co)
    world = np.array(shown.matrix_world)
    shown.to_mesh_clear()
    return co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]


def _fit(a, b) -> tuple:
    """``(turn, shift)`` of the rigid motion that takes the points *a* nearest
    to *b*."""
    from_, to = a.mean(axis=0), b.mean(axis=0)
    u, _s, vt = np.linalg.svd((a - from_).T @ (b - to))
    turn = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return turn, to - turn @ from_


def carry(obj, carrier, places) -> dict:
    """Have *obj*, which nothing moves, follow the simulated *carrier* from
    *places*, where its points were seen (``seen``). ``off`` is how far the
    farthest point is from its place, in meters: a part that was bent on the
    cloth hangs as it was drawn."""
    raw = seen(obj)
    if len(raw) != len(places):
        raise ValueError(iface_("'{name}' has other points than it showed; apply its modifiers").format(name=obj.name))
    mesh = carrier.data
    co = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", co)
    world = np.array(carrier.matrix_world)
    rest = co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
    # The places are seen with the carrier where it is now.
    turn, shift = _fit(rest, seen(carrier))
    at_rest = (places - shift) @ turn
    turn, shift = _fit(raw, at_rest)
    off = float(np.linalg.norm(raw @ turn.T + shift - at_rest, axis=1).max())
    mod = obj.modifiers.new(NAME, "NODES")
    mod.node_group = _nodes()
    mod.show_group_selector = False
    _set(mod, "Carrier", carrier)
    for point, index in zip(_POINTS, _corners(rest)):
        _set(mod, point, int(index))
        _set(mod, f"Rest {point}", [float(x) for x in rest[index]])
    _set(mod, "Shift", [float(x) for x in shift])
    _set(mod, "Turn", list(Matrix(turn.tolist()).to_euler()))
    obj.update_tag()
    return {**described(obj), "off": off}


def carrier_of(obj):
    owner, path = _place(modifier(obj), "Carrier")
    return owner.value if path == "value" else owner[path[2:-2]]


def described(obj) -> dict:
    carrier = carrier_of(obj)
    return {"object": obj.name, "piece": carrier.name if carrier is not None else "", "carried": True}


def carried(scene) -> list:
    return [obj for obj in scene.objects if modifier(obj) is not None]


def release(obj) -> bool:
    """Put *obj* back where it was made. False when nothing carries it."""
    mod = modifier(obj)
    if mod is None:
        return False
    group = mod.node_group
    obj.modifiers.remove(mod)
    if group.users == 0 and group.library is None:
        bpy.data.node_groups.remove(group)
    return True
