# File: finished_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The finished view: one object that shows the sewn pieces as a garment, with
# the seams joined, the cloth smooth and with a thickness. It reads the pieces
# through geometry nodes, so it follows every frame and every edit of theirs,
# and is never part of the simulation.
#
# Only a sewn seam joins cloth. The runs must be on the cut edges of their
# pieces and have closed; layers that merely touch stay apart.
#
# What each vertex of a piece is to the garment (its seam point, a kept corner)
# is held by the view's own mesh, one loose vertex per vertex of the pieces.
# Nothing is written on the meshes of the pieces. On a piece itself the view
# changes only what shows it: whether it renders, and the modifiers the view
# stands in for. ``PIECE`` on the object holds how those were.

import functools
import hashlib
import json
import re
import types
import zlib
from operator import attrgetter

import bpy  # pyright: ignore
import numpy as np
from bpy.props import BoolProperty, StringProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore

from ..core import edit_sync, finished, fold_lines
from ..core import seam as seam_math
from ..core.availability import refuse_when_unavailable
from ..core.numpy_mesh_utils import edge_vertex_indices, loop_edge_indices, loop_vertex_indices
from ..core.op_reports import told
from ..core.pattern import pattern_islands
from ..core.selection import active_object, mode, selected_objects
from ..core.stepped import WAIT, drain, in_thread, lent, sliced
from ..core.stepped_op import SteppedOperator
from ..core.utils import FINISHED_PIECE_MARK as PIECE
from ..core.utils import FINISHED_VIEW_MARK as MARK
from ..i18n.text import iface_, tip_
from ..models import tailor_piece
from ..models.groups import get_addon_data, invalidate_overlays, iterate_active_object_groups, member_index
from . import loop_surface, seam_ops, turn_edge_ops

_POINT, _SLACK, _CORNER = "ppf_seam_point", "ppf_seam_slack", "ppf_cut_corner"
_SHARE, _TURN, _SEAM = "ppf_seam_share", "ppf_seam_turn", "ppf_seam_number"
_VERTEX, _CLOSED, _HELD, _LINE = "ppf_vertex", "ppf_seam_closed", "ppf_held", "ppf_seam_line"
_MOVE, _INNER = "ppf_seam_move", "ppf_off_seams"
SIDE = "ppf_face_side"      # of a face of the view: 1 and 2 the two sides of the cloth, 0 its edge
_FOLD, _PRESSED = "ppf_sharp_fold", "ppf_pressed"
_DRAWN, _FACE, _FACING = "ppf_seam_drawn", "ppf_face", "ppf_facing"
_SOLVED, _THROUGH, _AROUND = "ppf_solved", "ppf_through", "ppf_around"
_ACROSS, _BORDER, _SHADE = "ppf_facing_across", "ppf_facing_border", "ppf_shade"
_WEIGHT, _TOUCHED, _MIDDLE = "bevel_weight_edge", "ppf_on_seam", "ppf_seam_middle"
# Turned edges: how far each vertex is from one, in metres of cloth, with its
# width and layers; then what the rim is rounded by.
_TO_TURN, _TURN_WIDE, _TURN_LAYERS = "ppf_to_turn", "ppf_turn_wide", "ppf_turn_layers"
_MID, _FACES, _OUTWARD, _ON_UV = "ppf_middle", "ppf_faces", "ppf_outward", "ppf_outward_uv"
_SIDE, _HALF, _RIM, _ROUND = "ppf_side", "ppf_half", "ppf_rim", "ppf_round"
_DOME, _FOLDED, _PLIES, _TURN_SIDE = "ppf_dome", "ppf_rim_folded", "ppf_plies", "ppf_turn_side"

# How near each vertex is to the two nearest seams and to an open edge, in
# metres of cloth, and the numbers of those seams.
_TO_SEAM, _BY_SEAM = ("ppf_to_seam", "ppf_to_seam_2"), ("ppf_by_seam", "ppf_by_seam_2")
_TO_EDGE = "ppf_to_edge"
# How worn each vertex is, from the fetched frames (``wear_ops``).
WORN = "ppf_worn"
# What the materials read of it: 1 there, 0 from NEAR metres on.
SEAM_NEAR, EDGE_NEAR, NEAR = "ppf_seam_near", "ppf_edge_near", 0.02
# In degrees. A fold line folded further makes an edge.
_TURNS_OVER = 115.0

NAME = "Finished View"
# The input of a piece's node that says where the furrows of its stitches are (``dent_ops``).
DENTS = "Dents"
LOOK = ("smoothness", "thickness", "seam_lines", "handmade", "stitch_dents", "wear", "fuzz", "lining", "facing", "edge")     # of ``FinishedLook``
# Seen from the ring round a point, how far it is moved out before smoothing,
# so that the smooth surface runs through the solved points.
# How far, and between which angles of a fold it fades out, by the kind of the
# Smooth modifier. Over triangles it reaches up to where a fold begins to be drawn
# as an edge: less far, the tightest folds come out flat, and further, one bulges
# and tears where points that are pushed out lie beside points that are held.
# Then between which angles a pressed fold becomes a crease, one that runs
# straight along the mesh, as a pleat does: late and slowly, its edge is sharp at
# one point and round at the next, and waves. A soft fold crosses the mesh and
# has no such line: creased early, it tears. The last value says that the points
# beside a sharp fold stay too: pushed out, they would go through its other half.
_HOLD = {"SUBSURF": (0.42, (0.7, 1.3), None, False), "NODES": (0.58, (1.3, 1.9), (1.6, 2.2), True)}
# In contact distances from the middle of what meets at a seam point: where it
# is closed, and from where its edges start to draw together, so that nothing
# jumps on the frame it closes. Two edges are up to twice as far apart, which
# is where Post Snap Exactly closes them (``seam_close.OPEN``); a point where
# several pieces meet is a little wider.
_SHUT, _DRAW = 0.8, 1.2
# How often a point of a seam moves to the middle of its two neighbours on it.
_EVEN = 6
# The groove at a closed seam: how far it reaches to each side, in contact
# distances of a yarn-thick cloth, and how deep it is in that width.
_WIDE, _DEEP = 0.17, 0.6
# In metres of cloth: how soon the thickness of a turned edge ends at its width.
_STEP = 0.002
# And at least how many edges of the drawn surface, where an edge changes sides.
_SPREAD = 2.5
# How much of the thickness of a turned edge is added on the side that shows.
_SHOWS = 0.125
# How far a cut edge stands out as a dome, in halves of the thickness: a turned
# one, folded, is a half circle, 1.
_CUT = 0.45
# In metres: how far the material of the edges goes over onto both faces, as paint
# does, and how high it lies on them.
_LAPS, _LIES = 0.0003, 0.00002
# What the view's own mesh holds of each vertex of the pieces.
_TABLE = ((_POINT, "INT"), (_SLACK, "FLOAT"), (_CORNER, "FLOAT"), (_SHARE, "FLOAT"), (_TURN, "FLOAT"), (_SEAM, "INT"),
          (_TO_SEAM[0], "FLOAT"), (_BY_SEAM[0], "INT"), (_TO_SEAM[1], "FLOAT"), (_BY_SEAM[1], "INT"), (_TO_EDGE, "FLOAT"),
          (_FACING, "FLOAT"), (_TO_TURN, "FLOAT"), (_TURN_WIDE, "FLOAT"), (_TURN_LAYERS, "FLOAT"), (_PLIES, "FLOAT"),
          (_TURN_SIDE, "FLOAT"), (_AROUND, "FLOAT"), (WORN, "FLOAT"))
# What a material reads of the layers of cloth at a point. These are kept on the
# corners of the faces: the two sides of a seam differ.
# Turned edges and seams apart: where they cross, the layers of both multiply.
STRIP_DEPTH, STRIP_LAYERS, PIECE_PLIES = "ppf_strip_depth", "ppf_strip_layers", "ppf_piece_plies"
ALLOWANCE_DEPTH, ALLOWANCE_LAYERS = "ppf_allowance_depth", "ppf_allowance_layers"
_TOLD = tuple((name, "FLOAT") for name in (STRIP_DEPTH, STRIP_LAYERS, ALLOWANCE_DEPTH, ALLOWANCE_LAYERS, PIECE_PLIES))
# Until the surface is smooth: where each corner lay on the pattern, and which way on
# it a face grows deeper in its strips.
_WAS, _DEEPER = "ppf_uv_was", {STRIP_DEPTH: "ppf_strip_way", ALLOWANCE_DEPTH: "ppf_allowance_way"}
# And of a view with a pleated seam: the band edge each vertex goes to.
_TIE_C, _TIE_D, _TIE_T, _TIE_OVER = "ppf_tie_c", "ppf_tie_d", "ppf_tie_t", "ppf_tie_layers"
_TIED = ((_TIE_C, "INT"), (_TIE_D, "INT"), (_TIE_T, "FLOAT"), (_TIE_OVER, "FLOAT"))
# Modifiers of a piece that the view stands in for. They add points, which
# would leave the seams of the piece without a partner.
_STANDS_IN_FOR = frozenset({"SUBSURF", "MULTIRES", "SOLIDIFY", "BEVEL"})


# Faces a step may make by dividing, whatever the size of the garment.
_MOST = 1.0e6


class _Nodes:
    """A geometry node group, written as nested calls."""

    def __init__(self, name):
        self.group = bpy.data.node_groups.new(name, "GeometryNodeTree")
        self.group[MARK] = True

    def socket(self, in_out, name="Geometry", kind="NodeSocketGeometry"):
        self.group.interface.new_socket(name, in_out=in_out, socket_type=kind)
        return self.group.nodes.new("NodeGroupInput" if in_out == "INPUT" else "NodeGroupOutput")

    def add(self, kind, inputs=(), **settings):
        """A node with its settings. *inputs*: ``(name or index, value)``,
        where an index counts the sockets in use."""
        # Blender looks through the whole tree after each new node, setting, value and
        # link, so what a node has already is not set again.
        node = self.group.nodes.new(kind)
        for key, value in settings.items():
            if getattr(node, key) != value:
                setattr(node, key, value)
        live = [s for s in node.inputs if s.enabled]
        for key, value in inputs:
            socket = live[key] if isinstance(key, int) else next(s for s in live if s.name == key)
            if isinstance(value, bpy.types.NodeSocket):
                self.group.links.new(value, socket)
            elif not isinstance(value, bool | int | float | str) or socket.default_value != value:
                socket.default_value = value
        return node

    def out(self, kind, inputs=(), **settings):
        """The first output in use of :meth:`add`."""
        return next(s for s in self.add(kind, inputs, **settings).outputs if s.enabled)

    def named(self, name, data_type):
        return self.out("GeometryNodeInputNamedAttribute", [("Name", name)], data_type=data_type)

    def store(self, geometry, name, value, data_type, domain):
        return self.out("GeometryNodeStoreNamedAttribute", [("Geometry", geometry), ("Name", name), ("Value", value)],
                        data_type=data_type, domain=domain)

    def compare(self, a, b, operation, data_type="FLOAT"):
        return self.out("FunctionNodeCompare", [(0, a), (1, b)], data_type=data_type, operation=operation)

    def times(self, a, b):
        return self.out("ShaderNodeMath", [(0, a), (1, b)], operation="MULTIPLY")

    def ramp(self, value, low, high):
        """0 at *low*, 1 at *high*, smooth between and level beyond."""
        return self.out("ShaderNodeMapRange", [("Value", value), ("From Min", low), ("From Max", high)],
                        interpolation_type="SMOOTHSTEP")

    def logic(self, operation, *values):
        return self.out("FunctionNodeBooleanMath", list(enumerate(values)), operation=operation)

    def math(self, operation, *values):
        return self.out("ShaderNodeMath", list(enumerate(values)), operation=operation)

    def vector(self, operation, *values):
        return self.out("ShaderNodeVectorMath", list(enumerate(values)), operation=operation)

    def scaled(self, value, by):
        return self.out("ShaderNodeVectorMath", [(0, value), ("Scale", by)], operation="SCALE")

    def finer(self, mesh, level, garment):
        """*mesh*, a part of *garment*, with each edge halved *level* times. Less often where it
        would then have more than twice the faces of the garment and more than ``_MOST``."""
        part, all_ = (self.add("GeometryNodeAttributeDomainSize", [("Geometry", shape)], component="MESH").outputs["Face Count"]
                      for shape in (mesh, garment))
        room = self.math("DIVIDE", self.math("MAXIMUM", self.times(all_, 2.0), _MOST), self.math("MAXIMUM", part, 1.0))
        # Each halving makes 4 faces of one.
        times = self.math("FLOOR", self.math("LOGARITHM", self.math("MAXIMUM", room, 1.0), 4.0))
        return self.out("GeometryNodeSubdivideMesh", [("Mesh", mesh), ("Level", self.math("MINIMUM", times, float(level)))])

    def within(self, name, shape, steps, *more):
        """Steps that put *shape* through a group of its own, which ``steps(n, shape)`` fills;
        *more* are geometries it is given after that one. Blender looks through a whole tree
        for all that is written to it, so two of half the size are made in half the time."""
        inner = _Nodes(name)
        for k in range(len(more) + 1):
            inner.group.interface.new_socket(f"Geometry {k}" if k else "Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        given = inner.group.nodes.new("NodeGroupInput").outputs[:len(more) + 1]
        end = inner.socket("OUTPUT")
        inner.group.links.new((yield from steps(inner, *given)), end.inputs[0])
        return self.out("GeometryNodeGroup", list(enumerate((shape, *more))), node_tree=inner.group)

    def finish(self, end, given, done, needs):
        """Link *done* to the output node *end*. Where the geometry *given* lacks an attribute of
        *needs*, because the modifier that writes it is off or gone, *given* goes on as it came."""
        there = None
        for name in needs:
            exists = self.add("GeometryNodeInputNamedAttribute", [("Name", name)]).outputs["Exists"]
            one = self.out("GeometryNodeSampleIndex", [("Geometry", given), ("Value", exists), ("Index", 0)],
                           data_type="BOOLEAN", domain="POINT")
            there = one if there is None else self.logic("AND", there, one)
        self.group.links.new(self.out("GeometryNodeSwitch", [("Switch", there), ("False", given), ("True", done)],
                                      input_type="GEOMETRY"), end.inputs[0])

    def number(self, truth):
        """1 where *truth* holds, else 0."""
        return self.out("GeometryNodeSwitch", [("Switch", truth), ("False", 0.0), ("True", 1.0)], input_type="FLOAT")


# What reads the settings of a node of each kind that a build could have left otherwise.
_settable: dict = {}


_PLAIN = frozenset((bool, int, float, str, type(None)))


def _written(owner) -> tuple:
    """The settings of *owner*, a node or a socket."""
    kind = type(owner)
    settings = _settable.get(kind)
    if settings is None:
        names = [p.identifier for p in owner.bl_rna.properties if not p.is_readonly and p.type != "COLLECTION"]
        settings = _settable[kind] = attrgetter(*names)
    found = []
    for value in settings(owner):
        if type(value) in _PLAIN:
            pass
        elif isinstance(value, bpy.types.NodeTree):
            value = "a group"           # ``_contents`` tells which, and what is in it
        elif isinstance(value, bpy.types.ID):
            value = value.session_uid
        elif not isinstance(value, bool | int | float | str | None):
            value = tuple(sorted(value) if isinstance(value, set) else value) if hasattr(value, "__len__") else type(value).__name__
        found.append(value)
    return tuple(found)


def _contents(group) -> list:
    """All that is in *group* and the groups in it: the sockets, the nodes with their
    settings, and the links. Not where on the pattern the stitches of a piece press in,
    which ``dent_ops.paint`` writes again."""
    place = {node.name: k for k, node in enumerate(group.nodes)}
    told, inner = [[(item.item_type, _written(item)) for item in group.interface.items_tree]], []
    for node in group.nodes:
        told.append((node.bl_idname, _written(node), [_written(s) for s in node.inputs if not _is_dents(s)],
                     [_written(s) for s in node.outputs]))
        tree = getattr(node, "node_tree", None)
        if tree is not None:
            inner += [tree] if tree not in inner else []
            told.append(inner.index(tree))
    told.append([(place[x.from_node.name], x.from_socket.identifier, place[x.to_node.name], x.to_socket.identifier, x.is_muted)
                 for x in group.links])
    return told + [_contents(one) for one in inner]


def _is_dents(socket) -> bool:
    return socket.name == DENTS


def _as_built(group) -> bytes:
    return hashlib.blake2b(repr(_contents(group)).encode(), digest_size=16).digest()


# What the node groups of the views were built from, and the name and :func:`_as_built` of
# each at the end of that, by ``session_uid``.
_built: dict = {}


class _Groups:
    """The node groups of a view made again. One built from the same and since
    unchanged goes over to the new view: Blender takes a second to build them all."""

    def __init__(self):
        self.held, self.of, self.over, self.read = {}, {}, [], {}
        self.before = {group.session_uid for group in bpy.data.node_groups}

    def look_at(self, old):
        """Steps that find the groups of the view *old* that can go over."""
        alive = {group.session_uid for group in bpy.data.node_groups}
        for uid in [uid for uid in _built if uid not in alive]:
            del _built[uid]
        for mod in old.modifiers if old is not None else ():
            group = getattr(mod, "node_group", None)
            key, name, was = _built.get(group.session_uid, (None,) * 3) if group is not None else (None,) * 3
            # A group that something else shows too would be changed under it.
            if key is not None and group.users == 1 and group.name == name and _as_built(group) == was:
                self.held[key] = group
            yield

    def give(self, view, name, key, make):
        """Steps that add the modifier *name* to *view* with the group that ``make()``
        builds from *key*, which names all that it reads. ``make()`` returns the group,
        or the steps that do."""
        key = name, key
        group = self.held.pop(key, None)
        if group is None:
            group = make()
            if isinstance(group, types.GeneratorType):
                group = yield from group
        else:
            self.over.append(group)
        self.of[key] = group
        view.modifiers.new(name, "NODES").node_group = group
        yield

    def take_over(self) -> None:
        """Once the old view is gone: what it was told of the stitches goes, and the
        groups built beside its own take the names those had."""
        for socket in [s for group in self.over for node in group.nodes for s in node.inputs if _is_dents(s)]:
            if any(socket.default_value):       # Blender goes through the tree for each one written
                socket.default_value = (0.0, 0.0, 0.0)
        for group in [g for g in bpy.data.node_groups if g.get(MARK) and g.session_uid not in self.before]:
            name = re.sub(r"\.\d{3,}$", "", group.name)
            if group.name != name:
                group.name = name

    def look_back(self):
        """Steps that read the groups given, once the look is written to them."""
        for key, group in self.of.items():
            self.read[key] = _as_built(group)
            yield

    def close(self) -> None:
        """Remember the groups given, now that they have their names."""
        for key, group in self.of.items():
            _built[group.session_uid] = key, group.name, self.read[key]


def _sew_key(pieces, turned, caught, *rest) -> tuple:
    """All that :func:`_sew_nodes_steps` reads of the pieces, and the *rest* it is given."""
    return tuple((o.session_uid, len(o.data.vertices), o.name in turned, o.name in caught, _render_uv(o), tuple(
        (slot.slot_index, slot.material.session_uid if slot.material else None) for slot in o.material_slots if slot.link == "OBJECT"))
        for o in pieces), *rest


def _piece_kind(obj, turned, uv, k) -> tuple:
    """What :func:`_piece_nodes` is built from: pieces that agree in it share a group."""
    own = _render_uv(obj)
    # Only a material of the mesh comes along by itself.
    slots = tuple((slot.slot_index, slot.material) for slot in obj.material_slots if slot.link == "OBJECT")
    return own if uv and own != uv else "", slots, turned, uv, k


def _piece_nodes(own, slots, turned, uv, k):
    """The group that gives the geometry of one piece as it is now, its points numbered
    from *Start* on. A piece whose mesh has other points than the view was made for gets
    no numbers, and so stays unsewn instead of being sewn at the wrong points.

    One group for all pieces of a kind: Blender looks through a whole tree for every node
    put into it, so a tree with the nodes of each piece took a time that grows with the
    square of how many there are."""
    from . import dent_ops

    n = _Nodes("Finished View Piece")
    for name, kind in (("Object", "NodeSocketObject"), ("Points", "NodeSocketInt"), ("Start", "NodeSocketFloat")):
        n.group.interface.new_socket(name, in_out="INPUT", socket_type=kind)
    obj, count, start, dents = n.socket("INPUT", DENTS, "NodeSocketVector").outputs[:4]
    end = n.socket("OUTPUT")
    shape = n.add("GeometryNodeObjectInfo", [("Object", obj)], transform_space="RELATIVE").outputs["Geometry"]
    points = n.add("GeometryNodeAttributeDomainSize", [("Geometry", shape)], component="MESH").outputs["Point Count"]
    same = n.compare(points, count, "EQUAL", "INT")
    index = n.out("ShaderNodeMath", [(0, n.out("GeometryNodeInputIndex")), (1, start)], operation="ADD")
    index = n.out("GeometryNodeSwitch", [("Switch", same), ("False", -1), ("True", index)], input_type="INT")
    shape = n.store(shape, _VERTEX, index, "INT", "POINT")
    if own:
        shape = n.store(shape, uv, n.named(own, "FLOAT_VECTOR"), "FLOAT2", "CORNER")
    for slot, material in slots:
        here = n.compare(n.out("GeometryNodeInputMaterialIndex"), slot, "EQUAL", "INT")
        shape = n.out("GeometryNodeSetMaterial", [("Geometry", shape), ("Selection", here), ("Material", material)])
    if turned:
        shape = n.out("GeometryNodeFlipFaces", [("Mesh", shape)])
    n.group.links.new(dent_ops.tell_map(n, shape, dents, k), end.inputs[0])
    return n.group


def _render_uv(obj) -> str:
    return next((layer.name for layer in obj.data.uv_layers if layer.active_render), "")


@member_index()
def reach_of(scene, pieces) -> float:
    """The distance the solver holds two of *pieces* apart at."""
    return 2.0 * max(sum(seam_ops.snap_ops._get_pair_contact_gaps(scene, a, a)) for a in pieces)


def _joined_uv(pieces) -> str:
    """The name the joined mesh has for the UV map that renders."""
    return next((name for name in map(_render_uv, reversed(pieces)) if name), "")


def _straight(n, position, ends, angle, creases, open_):
    """1 at a point with no sharp fold near that turns from one triangle to the
    next, and 0 beside one: a soft fold across the mesh runs along it for a few
    cells and then steps over. *open_*: where the mesh ends, a fold may end too.

    The middles of the sharp edges at a point lie on both sides of it, evenly, when
    the fold goes straight on."""
    # Worked out on the edges first: of what is mixed at a point there is no product.
    on = lambda domain, value, kind: n.out("GeometryNodeFieldOnDomain", [("Value", value)], data_type=kind, domain=domain)
    at_point = lambda value, kind: on("POINT", on("EDGE", value, kind), kind)
    a, b = (ends.outputs[name] for name in ("Position 1", "Position 2"))
    folded = n.ramp(angle, *creases)
    share = n.math("MAXIMUM", at_point(folded, "FLOAT"), 1e-6)
    middle = at_point(n.scaled(n.vector("ADD", a, b), n.times(0.5, folded)), "FLOAT_VECTOR")
    yield
    long = at_point(n.times(n.times(0.5, folded), n.out("ShaderNodeVectorMath", [(0, a), (1, b)], operation="DISTANCE")), "FLOAT")
    off = n.out("ShaderNodeVectorMath", [(0, middle), (1, n.scaled(position, share))], operation="DISTANCE")
    yield
    turns = n.times(n.ramp(n.math("DIVIDE", off, n.math("MAXIMUM", long, 1e-9)), 0.15, 0.35), n.ramp(share, 0.0, 1.0 / 6.0))
    turns = n.out("GeometryNodeSwitch", [("Switch", open_), ("False", turns), ("True", 0.0)], input_type="FLOAT")
    for _ in range(3):              # one cell further each time
        yield
        turns = n.ramp(n.out("GeometryNodeBlurAttribute", [("Value", turns), ("Iterations", 1), ("Weight", 1.0)],
                             data_type="FLOAT"), 0.0, 1.0 / 7.0)
    return n.math("SUBTRACT", 1.0, turns)


def _sew_nodes_steps(pieces, turned, reach, seams, hold, maps, tied=False, caught=()):
    """Steps that build the group that joins the pieces along their closed seams. *reach*: the
    distance the solver holds two pieces apart at; *seams*: how many are joined.
    *hold*: how far points move out before they are smoothed.
    *maps*: the UV map of the pattern of each piece (``dent_ops.maps_of``).
    *tied*: the view holds where pleated edges go (``finished.tie_table``).
    *caught*: the pieces that lie on a seam of others (``finished.caught_layers``)."""
    n = _Nodes("Finished View Sew")
    table = n.socket("INPUT").outputs[0]
    end = n.socket("OUTPUT")
    joined = n.add("GeometryNodeJoinGeometry")
    # A material that names no UV map reads the one that renders, and a mesh
    # has one name for it. The join takes that of the piece linked last.
    order = sorted(pieces, key=lambda o: bool(_render_uv(o)))
    uv, start, at = _joined_uv(pieces), {}, 0
    for obj in pieces:
        start[obj.name] = at
        at += len(obj.data.vertices)
    painted, place, made = sorted(set(maps)), {obj.name: k for k, obj in enumerate(pieces)}, {}
    for obj in order:
        kind = _piece_kind(obj, obj.name in turned, uv, painted.index(maps[place[obj.name]]))
        if kind not in made:
            made[kind] = _piece_nodes(*kind)
        node = n.add("GeometryNodeGroup", [("Object", obj), ("Points", len(obj.data.vertices)), ("Start", float(start[obj.name]))],
                     node_tree=made[kind])
        node.name = f"Piece {place[obj.name]}"          # ``_viewed`` finds the pieces by these
        n.group.links.new(node.outputs[0], joined.inputs[0])
        yield
    flaps = [(start[p.name], len(p.data.vertices)) for p in pieces if p.name in caught]
    shape = yield from n.within("Finished View Join", joined.outputs[0], lambda m, cloth, held: _join_nodes_steps(
        m, cloth, held, reach, seams, hold, uv, tied, flaps), table)
    n.group.links.new(shape, end.inputs[0])
    return n.group


def _join_nodes_steps(n, shape, table, reach, seams, hold, uv, tied, flaps):
    """Steps that join the pieces in *shape* where *table*, the view's own mesh, says that they
    meet. *uv*: the map of the pattern. *flaps*: ``(first, count)`` of the vertices of each
    piece that lies on a seam of others. The rest as :func:`_sew_nodes_steps`."""
    reach_out, fades, creases, beside = hold
    number = n.named(_VERTEX, "INT")
    if tied:
        # A tie names two vertices of the band by their numbers: put the points
        # in that order, so that a number is where its point is.
        shape = n.out("GeometryNodeSortElements", [("Geometry", shape), ("Sort Weight", number)], domain="POINT")
    for name, kind in _TABLE + _TOLD + (_TIED if tied else ()):
        value = n.out("GeometryNodeSampleIndex", [("Geometry", table), ("Value", n.named(name, kind)), ("Index", number)],
                      data_type=kind, domain="POINT")
        shape = n.store(shape, name, value, kind, "CORNER" if (name, kind) in _TOLD else "POINT")
        yield
    # The vertices of one seam point draw together as all of them come near,
    # and meet in their middle, or on the side with the larger share.
    point = n.named(_POINT, "INT")
    position = n.out("GeometryNodeInputPosition")
    middle = n.add("GeometryNodeFieldAverage", [(0, position), ("Group ID", point)],
                   data_type="FLOAT_VECTOR", domain="POINT").outputs["Mean"]
    away = n.out("ShaderNodeVectorMath", [(0, position), (1, middle)], operation="DISTANCE")
    widest = n.add("GeometryNodeFieldMinAndMax", [(0, away), ("Group ID", point)],
                   data_type="FLOAT", domain="POINT").outputs["Max"]
    share = n.named(_SHARE, "FLOAT")
    pulls = n.add("GeometryNodeFieldAverage", [
        (0, n.out("ShaderNodeVectorMath", [(0, position), ("Scale", share)], operation="SCALE")), ("Group ID", point)],
        data_type="FLOAT_VECTOR", domain="POINT").outputs["Mean"]
    shares = n.add("GeometryNodeFieldAverage", [(0, share), ("Group ID", point)],
                   data_type="FLOAT", domain="POINT").outputs["Mean"]
    meet = n.out("ShaderNodeVectorMath", [
        (0, pulls), ("Scale", n.out("ShaderNodeMath", [(0, 1.0), (1, shares)], operation="DIVIDE"))], operation="SCALE")
    yield
    slack = n.named(_SLACK, "FLOAT")
    near, far = (n.out("ShaderNodeMath", [(0, slack), (1, k * reach)], operation="ADD") for k in (_SHUT, _DRAW))
    sewn = n.compare(point, 0, "GREATER_THAN", "INT")
    shape = n.store(shape, _CLOSED, n.logic("AND", n.compare(widest, near, "LESS_THAN"), sewn), "BOOLEAN", "POINT")
    shut = n.named(_CLOSED, "BOOLEAN")
    yield
    drawn = n.out("ShaderNodeVectorMath", [
        (0, n.out("ShaderNodeVectorMath", [(0, meet), (1, position)], operation="SUBTRACT")),
        ("Scale", n.ramp(widest, far, near))], operation="SCALE")
    drawn = n.out("ShaderNodeVectorMath", [(0, position), (1, drawn)], operation="ADD")
    place = n.out("GeometryNodeSwitch", [("Switch", shut), ("False", drawn), ("True", meet)], input_type="VECTOR")
    ends = n.add("GeometryNodeInputMeshEdgeVertices")
    both = n.logic("AND", *(n.compare(n.out("GeometryNodeFieldAtIndex", [("Index", ends.outputs[k]), ("Value", point)],
                                            data_type="INT", domain="POINT"), 0, "GREATER_THAN", "INT") for k in (0, 1)))
    yield
    faces = n.out("GeometryNodeInputMeshEdgeNeighbors")
    shape = n.store(shape, _LINE, n.logic("AND", both, n.compare(faces, 1, "EQUAL", "INT")), "BOOLEAN", "EDGE")
    moved = sewn
    if tied:
        # A pleated edge goes to the point of the band's edge it is tied to.
        # The layers are points of their own, and the band stays.
        base = n.out("GeometryNodeSwitch", [("Switch", sewn), ("False", position), ("True", place)],
                     input_type="VECTOR")
        tie_ends = [n.named(name, "INT") for name in (_TIE_C, _TIE_D)]
        c, d = (n.out("GeometryNodeFieldAtIndex", [("Index", end), ("Value", base)],
                      data_type="FLOAT_VECTOR", domain="POINT") for end in tie_ends)
        # A piece whose mesh changed has no numbers, and its ties stay open.
        there = [n.compare(n.out("GeometryNodeFieldAtIndex", [("Index", end), ("Value", number)],
                                 data_type="INT", domain="POINT"), end, "EQUAL", "INT") for end in tie_ends]
        held = n.logic("AND", n.compare(tie_ends[0], -1, "GREATER_THAN", "INT"), n.logic("AND", *there))
        yield
        target = n.out("ShaderNodeVectorMath", [
            (0, c), (1, n.out("ShaderNodeVectorMath", [
                (0, n.out("ShaderNodeVectorMath", [(0, d), (1, c)], operation="SUBTRACT")),
                ("Scale", n.named(_TIE_T, "FLOAT"))], operation="SCALE"))], operation="ADD")
        away = n.out("ShaderNodeVectorMath", [(0, position), (1, target)], operation="DISTANCE")
        # What other seams join to a tied vertex comes with it, by one measure.
        of_point = n.add("GeometryNodeFieldMinAndMax", [(0, away), ("Group ID", point)],
                         data_type="FLOAT", domain="POINT").outputs["Max"]
        away = n.out("GeometryNodeSwitch", [("Switch", sewn), ("False", away), ("True", of_point)],
                     input_type="FLOAT")
        yield
        # The outermost of n layers is held up to n contact distances away.
        layers = n.named(_TIE_OVER, "FLOAT")
        near, far = (n.out("ShaderNodeMath", [(0, n.times(layers, reach)), (1, k * reach)], operation="ADD")
                     for k in (_SHUT, _DRAW))
        # From where the other seams put it, so that an open pleat opens none of them.
        pull = n.out("ShaderNodeVectorMath", [
            (0, n.out("ShaderNodeVectorMath", [(0, target), (1, base)], operation="SUBTRACT")),
            ("Scale", n.ramp(away, far, near))], operation="SCALE")
        onto = n.out("ShaderNodeVectorMath", [(0, base), (1, pull)], operation="ADD")
        place = n.out("GeometryNodeSwitch", [("Switch", held), ("False", place), ("True", onto)],
                      input_type="VECTOR")
        moved = n.logic("OR", sewn, held)
    yield
    shape = n.out("GeometryNodeSetPosition", [("Geometry", shape), ("Selection", moved), ("Position", place)])
    # What moved into one place is one point. The rest is not selected, so a
    # layer that lies on another is never merged with it.
    # A flap caught in a seam goes to the seam and stays a layer: joined to it, its
    # edge would have three faces, and a thickness would tear it open.
    layer = [n.logic("AND", n.compare(number, first - 1, "GREATER_THAN", "INT"), n.compare(number, first + count, "LESS_THAN", "INT"))
             for first, count in flaps]
    if layer:
        layer = functools.reduce(lambda a, b: n.logic("OR", a, b), layer)
        shape = n.out("GeometryNodeMergeByDistance", [
            ("Geometry", shape), ("Selection", n.logic("AND", shut, layer)), ("Distance", 1e-6)])
        shut = n.logic("AND", shut, n.logic("NOT", layer))
    shape = n.out("GeometryNodeMergeByDistance", [("Geometry", shape), ("Selection", shut), ("Distance", 1e-6)])
    yield
    # A fold pressed flat runs in a straight line, and a corner of the cut stays one.
    # Both come in by degrees with the angle, so that nothing jumps on the frame
    # where cloth folds past a limit.
    angle = n.out("GeometryNodeInputMeshEdgeAngle")
    # A marked fold line is pressed: it stays sharp at any angle of the cloth.
    marked = n.out("ShaderNodeMath", [(0, n.named(fold_lines.ATTRIBUTE, "FLOAT"))], operation="ABSOLUTE")
    pressed = n.ramp(marked, 10.0, 40.0)
    sharp = lambda low, high: n.out("ShaderNodeMath", [(0, n.ramp(angle, low, high)), (1, pressed)], operation="MAXIMUM")
    # The smooth surface runs inside the points it is made of. Move them out
    # first, square to the cloth, but not at an open edge or a fold, which are
    # kept already.
    held = n.out("GeometryNodeSwitch", [("Switch", n.compare(faces, 2, "NOT_EQUAL", "INT")),
                                        ("False", sharp(*fades)), ("True", 100.0)], input_type="FLOAT")
    shape = n.store(shape, _HELD, held, "FLOAT", "EDGE")
    if beside:
        folded = n.out("GeometryNodeSwitch", [("Switch", n.compare(faces, 2, "EQUAL", "INT")), ("False", 0.0),
                                              ("True", sharp(*fades))], input_type="FLOAT")
        shape = n.store(shape, _FOLD, folded, "FLOAT", "EDGE")
    yield
    # At a point this is the mean of its edges, and two of them make a fold.
    free = n.ramp(n.named(_HELD, "FLOAT"), 1.0 / 3.0, 0.0)
    closed = n.compare(faces, 1, "GREATER_THAN", "INT")
    shape = n.store(shape, _LINE, n.logic("AND", n.named(_LINE, "BOOLEAN"), closed), "BOOLEAN", "EDGE")
    yield
    shape = yield from _even_seams(n, shape, _EVEN, free)
    # A seam the cloth turns over at, as where a facing meets its edge, is that
    # edge and gets no line. The whole seam says so, or the line would break up.
    # The number is 0 where seams meet, so one end of an edge there still has it.
    number = n.out("ShaderNodeMath", [(k, n.out("GeometryNodeFieldAtIndex", [
        ("Index", ends.outputs[k]), ("Value", n.named(_SEAM, "INT"))], data_type="INT", domain="POINT")) for k in (0, 1)],
        operation="MAXIMUM")
    yield
    line = n.named(_LINE, "BOOLEAN")
    # Edges beside the seam share its number. They are counted out.
    folds, edges = (n.add("GeometryNodeFieldAverage", [(0, value), ("Group ID", number)], data_type="FLOAT",
                          domain="EDGE").outputs["Mean"] for value in (n.times(angle, line), line))
    shape = n.store(shape, _DRAWN, n.logic("AND", line, n.compare(folds, n.times(edges, 2.0), "LESS_THAN")), "BOOLEAN", "EDGE")
    yield
    shape = yield from _tell_edges(n, shape, seams, number)
    shape = n.store(shape, _SOLVED, position, "FLOAT_VECTOR", "POINT")
    normal = n.add("GeometryNodeInputNormal").outputs["Normal"]
    ring = n.out("GeometryNodeBlurAttribute", [("Value", position), ("Iterations", 1), ("Weight", 1.0)],
                 data_type="FLOAT_VECTOR")
    off = n.add("ShaderNodeVectorMath", [(0, n.vector("SUBTRACT", position, ring)), (1, normal)],
                operation="DOT_PRODUCT").outputs["Value"]
    out = n.times(n.times(off, reach_out), free)
    yield
    if beside:
        # A fold passes through a point along two of its edges, of six or so, and
        # through two of the neighbours of a point beside it.
        on_fold = n.ramp(n.named(_FOLD, "FLOAT"), 0.0, 1.0 / 3.0)
        around = n.out("GeometryNodeBlurAttribute", [("Value", on_fold), ("Iterations", 1), ("Weight", 1.0)],
                       data_type="FLOAT")
        out = n.times(out, n.ramp(around, 2.0 / 7.0, 0.0))
    shape = n.out("GeometryNodeSetPosition", [("Geometry", shape), ("Offset", n.scaled(normal, out))])
    yield
    shape = yield from n.within("Finished View Through Seams", shape, lambda m, cloth: _through_seams(m, cloth, reach, triangles=bool(beside)))
    crease = sharp(1.9, 2.9)
    if creases:
        open_ = n.compare(n.out("GeometryNodeFieldOnDomain", [("Value", n.out("GeometryNodeSwitch", [
            ("Switch", closed), ("False", 1.0), ("True", 0.0)], input_type="FLOAT"))], data_type="FLOAT", domain="EDGE"), 0.0,
            "GREATER_THAN")
        yield
        straight = yield from _straight(n, position, ends, angle, creases, open_)
        shape = n.store(shape, _PRESSED, straight, "FLOAT", "POINT")
        yield
        crease = n.math("MAXIMUM", crease, n.times(n.ramp(angle, *creases), n.named(_PRESSED, "FLOAT")))
    shape = n.store(shape, "crease_edge", crease, "FLOAT", "EDGE")
    shape = n.store(shape, "crease_vert", n.named(_CORNER, "FLOAT"), "FLOAT", "POINT")
    shape = n.add("GeometryNodeSetShadeSmooth", [(0, shape)]).outputs[0]
    yield
    if uv:
        shape = yield from n.within("Finished View Places", shape, lambda m, cloth: _note_places(m, cloth, uv))
    return shape


def _through_seams(n, shape, reach, triangles):
    """Move the points of the drawn seams of *shape* so that the smooth surface comes
    within half the contact distance *reach* of where they were solved. It cuts a
    seam on a ridge off, as any corner, and what lies under the ridge shows. By a
    half, two layers do not meet. Where a seam runs out at an open edge it goes
    right through, as the edge has a corner there. Where a slit begins it does not:
    both open edges run on the same way, and would drag the point into the seam."""
    position = n.out("GeometryNodeInputPosition")
    mean = lambda value, kind: n.out("GeometryNodeFieldOnDomain", [("Value", value)], data_type=kind, domain="EDGE")
    normal = n.add("GeometryNodeInputNormal").outputs["Normal"]
    count = n.add("GeometryNodeInputMeshVertexNeighbors").outputs["Vertex Count"]
    ends = n.add("GeometryNodeInputMeshEdgeVertices")
    middle = n.scaled(n.vector("ADD", ends.outputs["Position 1"], ends.outputs["Position 2"]), 0.5)
    yield
    seam = n.number(n.named(_DRAWN, "BOOLEAN"))
    open_ = n.number(n.compare(n.out("GeometryNodeInputMeshEdgeNeighbors"), 1, "EQUAL", "INT"))
    seams, rims = (n.times(mean(value, "FLOAT"), count) for value in (seam, open_))       # how many edges of a point
    yield
    inner = n.logic("AND", n.compare(seams, 0.5, "GREATER_THAN"), n.compare(rims, 0.5, "LESS_THAN"))
    yield
    # Another piece sewn across a seam brings its open edges to the middle of it: no end.
    end = n.logic("AND", n.logic("AND", n.compare(seams, 0.5, "GREATER_THAN"), n.compare(seams, 1.5, "LESS_THAN")),
                  n.logic("AND", n.compare(rims, 1.5, "GREATER_THAN"), n.compare(rims, 2.5, "LESS_THAN")))
    end = n.logic("AND", end, n.compare(n.named(_AROUND, "FLOAT"), 0.75, "LESS_THAN"))
    # A corner of the cut is passed through already.
    shape = n.store(shape, _THROUGH, n.times(n.number(n.logic("OR", inner, end)), n.math("SUBTRACT", 1.0, n.named(_CORNER, "FLOAT"))),
                    "FLOAT", "POINT")
    rim = n.compare(mean(open_, "FLOAT"), 1e-6, "GREATER_THAN")
    whole = n.math("DIVIDE", n.math("ADD", count, 1.0), n.math("MAXIMUM", count, 1.0))
    for _ in range(3):                                  # the points beside one move too
        yield
        # Where the surface passes a point: a part of the way to the mean of those
        # round it, and along an open edge a third of the way to those beside it.
        ring = n.out("GeometryNodeBlurAttribute", [("Value", position), ("Iterations", 1), ("Weight", 1.0)],
                     data_type="FLOAT_VECTOR")
        inside = n.scaled(n.vector("SUBTRACT", ring, position), n.times(whole, 0.5 if triangles else 0.6))
        beside = n.scaled(mean(n.scaled(middle, open_), "FLOAT_VECTOR"),
                          n.math("DIVIDE", 1.0, n.math("MAXIMUM", mean(open_, "FLOAT"), 1e-6)))
        yield
        along = n.scaled(n.vector("SUBTRACT", beside, position), 2.0 / 3.0)
        passes = n.vector("ADD", position, n.out(
            "GeometryNodeSwitch", [("Switch", rim), ("False", inside), ("True", along)], input_type="VECTOR"))
        short = n.vector("SUBTRACT", n.named(_SOLVED, "FLOAT_VECTOR"), passes)
        # Square to the cloth: along it, a seam between wide and narrow cells may slide.
        square = n.scaled(normal, n.add("ShaderNodeVectorMath", [(0, short), (1, normal)], operation="DOT_PRODUCT").outputs["Value"])
        short = n.out("GeometryNodeSwitch", [("Switch", rim), ("False", square), ("True", short)], input_type="VECTOR")
        yield
        size = n.add("ShaderNodeVectorMath", [(0, short)], operation="LENGTH").outputs["Value"]
        over = n.math("DIVIDE", n.math("MAXIMUM", n.math("SUBTRACT", size, 0.5 * reach), 0.0), n.math("MAXIMUM", size, 1e-9))
        yield
        part = n.math("MAXIMUM", over, n.number(rim))
        # A point moves the surface at it by two thirds of its own motion.
        shape = n.out("GeometryNodeSetPosition", [("Geometry", shape), (
            "Offset", n.scaled(short, n.times(n.times(part, 1.5), n.named(_THROUGH, "FLOAT"))))])
    return shape


def _tell_edges(n, shape, seams, number):
    """Store how far each point is from a seam and from an edge. A seam the
    cloth turns over at counts as an edge. *number*: the seam of each edge."""
    line, drawn = n.named(_LINE, "BOOLEAN"), n.named(_DRAWN, "BOOLEAN")
    # One point per seam, in the order of their numbers, before a point for each
    # edge on one: the mean over a number, read at the point of that number.
    on = n.store(shape, _BY_SEAM[0], number, "INT", "EDGE")
    on = n.store(on, _DRAWN, n.logic("NOT", drawn), "BOOLEAN", "EDGE")
    on = n.out("GeometryNodeMeshToPoints", [("Mesh", on), ("Selection", line)], mode="EDGES")
    each = n.out("GeometryNodePoints", [("Count", seams + 1)])
    each = n.store(each, _BY_SEAM[0], n.out("GeometryNodeInputIndex"), "INT", "POINT")
    table = n.add("GeometryNodeJoinGeometry")
    for part in (on, each):                     # the last one linked comes first
        n.group.links.new(part, table.inputs[0])
    over = n.add("GeometryNodeFieldAverage", [(0, drawn), ("Group ID", n.named(_BY_SEAM[0], "INT"))],
                 data_type="FLOAT", domain="POINT").outputs["Mean"]
    to_seam, to_edge = finished.FAR, n.named(_TO_EDGE, "FLOAT")
    for distance, by in zip(_TO_SEAM, _BY_SEAM):
        yield
        share = n.out("GeometryNodeSampleIndex", [("Geometry", table.outputs[0]), ("Value", over), ("Index", n.named(by, "INT"))],
                      data_type="FLOAT", domain="POINT")
        turned = n.compare(share, 0.25, "GREATER_THAN")
        far = n.named(distance, "FLOAT")
        seam, edge = (n.out("GeometryNodeSwitch", [("Switch", turned), ("False", a), ("True", b)], input_type="FLOAT")
                      for a, b in ((far, finished.FAR), (finished.FAR, far)))
        to_seam = n.out("ShaderNodeMath", [(0, to_seam), (1, seam)], operation="MINIMUM")
        to_edge = n.out("ShaderNodeMath", [(0, to_edge), (1, edge)], operation="MINIMUM")
    yield
    # Stored one after the other, so the first must not be read by the second.
    shape = n.store(shape, SEAM_NEAR, to_seam, "FLOAT", "POINT")
    return n.store(shape, EDGE_NEAR, to_edge, "FLOAT", "POINT")


def _even_seams(n, shape, times, free, carry=0):
    """Lay the points of the closed seams in an even line, by *times* rounds.
    They move within the cloth, so that a fold across the seam stays, and any
    way where the cloth turns over at the seam (*free* is 0). Points where seams
    meet or end, and where one turns a corner of the pattern, stay.
    *carry*: in how many rounds the cloth next to a seam goes along, less and less
    away from it. Alone, a seam moves over the next row of points and tears. It
    also starts from the line where the seam was solved, as uneven triangles beside
    it draw the smooth surface, and the seam with it, to one side."""
    position = n.out("GeometryNodeInputPosition")
    normal = n.add("GeometryNodeInputNormal").outputs["Normal"]
    start = position
    if carry:
        # Within the cloth only, as how high the seam runs is the surface's. The lines
        # alone, below, have no faces to tell which way that is.
        slide = n.vector("SUBTRACT", n.named(_SOLVED, "FLOAT_VECTOR"), position)
        slide = n.vector("SUBTRACT", slide, n.scaled(normal, n.add(
            "ShaderNodeVectorMath", [(0, slide), (1, normal)], operation="DOT_PRODUCT").outputs["Value"]))
        # The end of a seam within the cloth, as the tip of a dart, slides back too, or the
        # line jumps aside there. At an open edge the surface passes through it already.
        mean = lambda value: n.out("GeometryNodeFieldOnDomain", [("Value", n.number(value))], data_type="FLOAT", domain="EDGE")
        count = n.add("GeometryNodeInputMeshVertexNeighbors").outputs["Vertex Count"]
        cut = n.logic("AND", n.compare(n.times(mean(n.named(_LINE, "BOOLEAN")), count), 1.5, "LESS_THAN"),
                      n.compare(mean(n.compare(n.out("GeometryNodeInputMeshEdgeNeighbors"), 1, "EQUAL", "INT")), 1e-6, "GREATER_THAN"))
        yield
        slide = n.scaled(slide, n.number(n.logic("NOT", cut)))
        shape = n.store(shape, _MOVE, n.vector("ADD", position, n.scaled(slide, free)), "FLOAT_VECTOR", "POINT")
    yield
    lines = n.out("GeometryNodeDeleteGeometry", [("Geometry", shape), ("Selection", n.logic("NOT", n.named(_LINE, "BOOLEAN")))],
                  domain="EDGE", mode="EDGE_FACE")
    beside = n.add("GeometryNodeInputMeshVertexNeighbors").outputs["Vertex Count"]
    along = n.logic("AND", n.compare(beside, 2, "EQUAL", "INT"), n.compare(n.named(_TURN, "FLOAT"), 1e-3, "LESS_THAN"))

    def blurred(value):
        return n.out("GeometryNodeBlurAttribute", [("Value", value), ("Iterations", times), ("Weight", along)],
                     data_type="FLOAT_VECTOR")

    # Blurring alone draws a neckline in, and the skin shows. What the second
    # blur takes away is given back, which leaves a wide curve where it is.
    if carry:
        # Without a round there is nothing to even: the seam is where the solve put it.
        slid = n.logic("AND", n.logic("OR", along, n.compare(beside, 1, "EQUAL", "INT")), n.compare(times, 0, "GREATER_THAN", "INT"))
        start = n.out("GeometryNodeSwitch", [("Switch", slid), ("False", position), ("True", n.named(_MOVE, "FLOAT_VECTOR"))], input_type="VECTOR")
    yield
    once = blurred(start)
    even = n.out("ShaderNodeVectorMath", [
        (0, n.out("ShaderNodeVectorMath", [(0, once), ("Scale", 2.0)], operation="SCALE")), (1, blurred(once))],
        operation="SUBTRACT")
    even = n.out("GeometryNodeSampleIndex", [("Geometry", lines), ("Value", even), ("Index", n.out("GeometryNodeInputIndex"))],
                 data_type="FLOAT_VECTOR", domain="POINT")
    yield
    move = n.out("ShaderNodeVectorMath", [(0, even), (1, position)], operation="SUBTRACT")
    out = n.add("ShaderNodeVectorMath", [(0, move), (1, normal)], operation="DOT_PRODUCT").outputs["Value"]
    out = n.out("ShaderNodeVectorMath", [(0, normal), ("Scale", n.times(out, free))], operation="SCALE")
    move = n.vector("SUBTRACT", move, out)
    if carry:
        # The seams and the open edges keep what they have, and the rest takes the
        # mean of its neighbours, again and again.
        yield
        shape = n.store(shape, _MOVE, move, "FLOAT_VECTOR", "POINT")
        edges = n.out("GeometryNodeSwitch", [("Switch", n.logic("OR", n.named(_LINE, "BOOLEAN"), n.compare(
            n.out("GeometryNodeInputMeshEdgeNeighbors"), 2, "NOT_EQUAL", "INT"))), ("False", 1.0), ("True", 0.0)], input_type="FLOAT")
        inner = n.compare(n.out("GeometryNodeFieldOnDomain", [("Value", edges)], data_type="FLOAT", domain="EDGE"), 0.9999, "GREATER_THAN")
        shape = n.store(shape, _INNER, inner, "BOOLEAN", "POINT")
        move = n.out("GeometryNodeBlurAttribute", [("Value", n.named(_MOVE, "FLOAT_VECTOR")), ("Iterations", carry),
                                                  ("Weight", n.number(n.named(_INNER, "BOOLEAN")))], data_type="FLOAT_VECTOR")
    return n.out("GeometryNodeSetPosition", [("Geometry", shape), ("Offset", move)])


def _note_places(n, shape, uv):
    """Keep on *shape* what :func:`_set_depths` needs. *uv*: its map of the pattern."""
    start = n.out("GeometryNodeCornersOfFace", [("Face Index", n.out("GeometryNodeInputIndex"))])
    # Two ways across the face, for three corners as for four: from the first to the
    # third, and from the second to the last.
    corners = [start] + [n.out("GeometryNodeOffsetCornerInFace", [("Corner Index", start), ("Offset", k)]) for k in (1, 2, -1)]
    def ways(name, kind):
        value = n.named(name, kind)
        at = [n.out("GeometryNodeFieldAtIndex", [("Value", value), ("Index", corner)], data_type=kind, domain="CORNER")
              for corner in corners]
        less = n.math if kind == "FLOAT" else n.vector
        return less("SUBTRACT", at[2], at[0]), less("SUBTRACT", at[3], at[1])

    (ax, ay), (bx, by) = (n.add("ShaderNodeSeparateXYZ", [(0, way)]).outputs[:2] for way in ways(uv, "FLOAT_VECTOR"))
    yield
    cross = lambda a, b, c, d: n.math("SUBTRACT", n.times(a, b), n.times(c, d))
    size = cross(ax, by, ay, bx)
    for name, kept in _DEEPER.items():
        yield
        one, two = ways(name, "FLOAT")
        yield
        # A face of no size on the pattern divides by 0, which gives 0 here.
        way = n.out("ShaderNodeCombineXYZ", [(0, n.math("DIVIDE", cross(one, by, two, ay), size)),
                                             (1, n.math("DIVIDE", cross(two, ax, one, bx), size))])
        shape = n.store(shape, kept, way, "FLOAT_VECTOR", "FACE")
    yield
    return n.store(shape, _WAS, n.named(uv, "FLOAT_VECTOR"), "FLOAT_VECTOR", "CORNER")


def _set_depths(n, shape, uv):
    """How deep a point lies in a strip goes with its place on the pattern. A smooth
    surface moves the cloth along itself, and the pattern's map with it, but divides
    other numbers evenly: the border of a strip would step from cell to cell. So each
    depth is taken on by as far as the map has moved. It stays even within a cell, so
    that a strip keeps its corner."""
    if not uv:
        return shape
    moved = n.vector("SUBTRACT", n.named(uv, "FLOAT_VECTOR"), n.named(_WAS, "FLOAT_VECTOR"))
    for name, kept in _DEEPER.items():
        more = n.out("ShaderNodeVectorMath", [(0, moved), (1, n.named(kept, "FLOAT_VECTOR"))], operation="DOT_PRODUCT")
        shape = n.store(shape, name, n.math("ADD", n.named(name, "FLOAT"), more), "FLOAT", "CORNER")
    for name in (_WAS, *_DEEPER.values()):
        shape = n.out("GeometryNodeRemoveAttribute", [("Geometry", shape), ("Name", name)])
    return shape


def _seam_nodes_steps(uv):
    """Steps that build the group that evens the seams of the smooth surface. Dividing the faces
    draws a seam to and fro between its stitches. Its points slide back within
    the surface. A crease would straighten the seam too, but shows as a ridge."""
    n = _Nodes("Finished View Seams")
    yield
    whole = _set_depths(n, n.socket("INPUT").outputs[0], uv)
    end = n.socket("OUTPUT")
    times = n.add("GeometryNodeSwitch", [("Switch", n.out("GeometryNodeIsViewport"))], input_type="INT")
    times.name = "Rounds"           # ``update_look`` sets them
    free = n.ramp(n.named(_HELD, "FLOAT"), 1.0 / 3.0, 0.0)
    rounds = next(s for s in times.outputs if s.enabled)
    yield
    shape = yield from _even_seams(n, whole, rounds, free, rounds)
    yield
    # Up to here these two are metres of cloth, which dividing the faces keeps even.
    for name in (SEAM_NEAR, EDGE_NEAR):
        near = n.out("ShaderNodeMapRange", [("Value", n.named(name, "FLOAT")), ("From Min", 0.0), ("From Max", NEAR),
                                            ("To Min", 1.0), ("To Max", 0.0)])
        shape = n.store(shape, name, near, "FLOAT", "POINT")
    # ``_lining_nodes`` tells the sides of the cloth by the number of each face.
    shape = n.store(shape, _FACE, n.out("GeometryNodeInputIndex"), "INT", "FACE")
    n.group.links.new(shape, end.inputs[0])
    return n.group


def _sides_nodes():
    """The group that tells each face which side of the cloth it is on, for what
    is sewn to it. Thickness writes the faces it got, then a copy of each on the
    other side, then the edges. The groups after this one divide faces, and
    their numbers tell no side any more."""
    n = _Nodes("Finished View Sides")
    whole = n.socket("INPUT").outputs[0]
    end = n.socket("OUTPUT")
    face, index = n.named(_FACE, "INT"), n.out("GeometryNodeInputIndex")
    last = n.add("GeometryNodeAttributeStatistic", [("Geometry", whole), ("Attribute", face)],
                 data_type="FLOAT", domain="FACE").outputs["Max"]
    copy = n.math("ADD", n.math("ADD", face, last), 1.0)
    first, second = (n.number(n.compare(index, one, "EQUAL", "INT")) for one in (face, copy))
    told = n.math("ADD", first, n.times(second, 2.0))
    n.finish(end, whole, n.store(whole, SIDE, told, "INT", "FACE"), [_FACE])
    return n.group


def _lining_nodes(inside):
    """The group that gives the inside of the cloth the lining's material.
    Thickness writes the faces it got, then a copy of each on the other side of
    the cloth, then the edges. *inside* is 1 when the copies are the inside."""
    n = _Nodes("Finished View Lining")
    given = whole = n.socket("INPUT").outputs[0]
    end = n.socket("OUTPUT")
    face = n.named(_FACE, "INT")
    last = n.add("GeometryNodeAttributeStatistic", [("Geometry", whole), ("Attribute", face)],
                 data_type="FLOAT", domain="FACE").outputs["Max"]
    index = n.out("GeometryNodeInputIndex")
    side = n.out("ShaderNodeMath", [(0, face), (1, n.times(n.out("ShaderNodeMath", [(0, last), (1, 1.0)], operation="ADD"), inside))],
                 operation="ADD")
    # Faces are compared one by one. An edge face has the number of the face it grew from.
    inner = n.compare(index, side, "EQUAL", "INT")
    # Those the edge of the facing runs through are left to ``_border_nodes``.
    ends = n.add("GeometryNodeInputMeshEdgeVertices")
    here = n.out("GeometryNodeSwitch", [("Switch", _lined(n)), ("False", 0.0), ("True", 1.0)], input_type="FLOAT")
    sides = [n.out("GeometryNodeFieldAtIndex", [("Index", ends.outputs[k]), ("Value", here)], data_type="FLOAT", domain="POINT")
             for k in (0, 1)]
    across = n.out("ShaderNodeVectorMath", [(0, sides[0]), (1, sides[1])], operation="DISTANCE")
    whole = n.store(whole, _ACROSS, across, "FLOAT", "EDGE")
    border = n.logic("AND", inner, n.compare(n.named(_ACROSS, "FLOAT"), 0.0, "GREATER_THAN"))
    whole = n.store(whole, _BORDER, border, "BOOLEAN", "FACE")
    chosen = n.logic("AND", n.logic("AND", inner, _lined(n)), n.logic("NOT", n.named(_BORDER, "BOOLEAN")))
    lined = n.add("GeometryNodeSetMaterial", [("Geometry", whole), ("Selection", chosen)])
    lined.name = "Lining"           # ``update_look`` sets its material
    n.finish(end, given, lined.outputs[0], [_FACE])
    return n.group


def _lined(n):
    """Whether the lining is seen here, and not the facing: at half, it is."""
    return n.compare(n.named(_FACING, "FLOAT"), 0.501, "LESS_THAN")


def _border_nodes():
    """The group that ends the lining in a line instead of in the steps of the
    faces: those the line runs through, and only they, are divided."""
    n = _Nodes("Finished View Facing")
    given = whole = n.socket("INPUT").outputs[0]
    end = n.socket("OUTPUT")
    whole = n.store(whole, _SHADE, n.add("GeometryNodeInputNormal").outputs["Normal"], "FLOAT_VECTOR", "CORNER")
    parts = n.add("GeometryNodeSeparateGeometry", [("Geometry", whole), ("Selection", n.named(_BORDER, "BOOLEAN"))], domain="FACE")
    fine = n.finer(parts.outputs["Selection"], 3, given)
    lined = n.add("GeometryNodeSetMaterial", [("Geometry", fine), ("Selection", _lined(n))])
    lined.name = "Lining"           # ``update_look`` sets its material
    both = n.add("GeometryNodeJoinGeometry")
    for shape in (lined.outputs[0], parts.outputs["Inverted"]):
        n.group.links.new(shape, both.inputs[0])
    # The light must not show where they were parted.
    shape = n.out("GeometryNodeSetMeshNormal", [("Mesh", both.outputs[0]), ("Custom Normal", n.named(_SHADE, "FLOAT_VECTOR"))],
                  mode="FREE", domain="CORNER")
    n.finish(end, given, shape, [_BORDER])
    return n.group


def _faces_out(objects, turned) -> bool:
    """Whether the cloth of the garment made of *objects*, those *turned*
    counted the other way round, faces away from its middle."""
    normals, centers, areas = [], [], []
    for obj in objects:
        polygons, world = obj.data.polygons, np.array(obj.matrix_world)
        normal, center, area = (np.empty(k * len(polygons), dtype=np.float32) for k in (3, 3, 1))
        polygons.foreach_get("normal", normal)
        polygons.foreach_get("center", center)
        polygons.foreach_get("area", area)
        # A normal turns with the inverse of the matrix, transposed.
        normals.append(normal.reshape(-1, 3) @ np.linalg.pinv(world[:3, :3]) * (-1.0 if obj.name in turned else 1.0))
        centers.append(center.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3])
        areas.append(area)
    normals, centers, areas = map(np.concatenate, (normals, centers, areas))
    middle = (centers * areas[:, None]).sum(axis=0) / max(float(areas.sum()), 1e-30)
    return float((areas * (normals * (centers - middle)).sum(axis=1)).sum()) >= 0.0


def _edge_nodes():
    """The group that shades the turned edge on its own, so that the light on
    the last row of faces does not lean over it."""
    n = _Nodes("Finished View Edge")
    whole = n.socket("INPUT").outputs[0]
    end = n.socket("OUTPUT")
    flat = n.compare(n.out("GeometryNodeInputMeshEdgeAngle"), 0.9, "LESS_THAN")
    shape = n.add("GeometryNodeSetShadeSmooth", [(0, whole), ("Shade Smooth", flat)], domain="EDGE").outputs[0]
    n.group.links.new(shape, end.inputs[0])
    return n.group


def _bevel_node() -> bool:
    """Whether this Blender can bevel in a node group, from 5.2 on. It lays the
    points beside the seams in a third of the time of the modifier, which goes
    through the whole garment for them."""
    return hasattr(bpy.types, "GeometryNodeMeshBevel")


def _mark_nodes(width):
    """The group that lays points beside the closed seams, but those at a turned
    edge, up to *width* away. An older Blender leaves it to a modifier. It rounds no
    folded edges: Bevel has no limit in a node group, and where two of them met at a
    narrow angle it threw a spike far out of the cloth."""
    n = _Nodes("Finished View Seam Sides")
    whole = n.socket("INPUT").outputs[0]
    end = n.socket("OUTPUT")
    on = n.named(_DRAWN, "BOOLEAN")
    if _bevel_node():
        shows = n.add("FunctionNodeInputBool")
        shows.name = "Seam Lines"                # ``update_look`` sets it
        on = n.logic("AND", on, shows.outputs[0])
    drawn = n.number(on)
    shape = n.store(whole, _WEIGHT, drawn, "FLOAT", "EDGE")
    shape = n.store(shape, _TOUCHED, drawn, "FLOAT", "POINT")
    if _bevel_node():
        sides = n.add("GeometryNodeMeshBevel", [
            ("Mesh", shape), ("Selection", on), ("Segments", 4),
            *((f"{end_} {side} Offset", width) for end_ in ("Start", "End") for side in ("Left", "Right"))]).outputs
        shape = n.store(sides["Mesh"], _MIDDLE, sides["Mid Edge"], "BOOLEAN", "EDGE")
    n.group.links.new(shape, end.inputs[0])
    return n.group


def _turned_sides_nodes_steps(uv):
    """Steps that build the group that remembers what the sheet was before it got its thickness:
    its middle, the way it faces, and on a cut edge the way out of the cloth, in
    space and on the pattern *uv*, there per metre of cloth."""
    n = _Nodes("Finished View Turned Sides")
    whole = n.socket("INPUT").outputs[0]
    end = n.socket("OUTPUT")
    position, normal = n.out("GeometryNodeInputPosition"), n.add("GeometryNodeInputNormal").outputs["Normal"]
    shape = n.store(whole, _MID, position, "FLOAT_VECTOR", "POINT")
    shape = n.store(shape, _FACES, normal, "FLOAT_VECTOR", "POINT")

    def at(value, step):
        """*value* at the corner *step* further round the face."""
        if not step:
            return value
        index = n.out("GeometryNodeOffsetCornerInFace", [("Offset", step)])
        return n.out("GeometryNodeFieldAtIndex", [("Index", index), ("Value", value)], data_type="FLOAT_VECTOR", domain="CORNER")

    # The two sides of each face corner that are cut edges. The corners run round
    # the face with the cloth on their left, so the way out is to the right.
    beside, edges = n.out("GeometryNodeInputMeshEdgeNeighbors"), n.add("GeometryNodeEdgesOfCorner")
    pattern = n.named(uv, "FLOAT_VECTOR") if uv else None
    if uv:              # a pattern drawn from the back runs the other way
        around = n.vector("CROSS_PRODUCT", n.vector("SUBTRACT", at(pattern, 1), pattern), n.vector("SUBTRACT", at(pattern, -1), pattern))
        hand = n.math("SIGN", n.add("ShaderNodeSeparateXYZ", [(0, around)]).outputs[2])
    out, on_uv, count = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0
    for name, a, b in (("Next Edge Index", 0, 1), ("Previous Edge Index", -1, 0)):
        yield
        cut = n.number(n.compare(n.out("GeometryNodeFieldAtIndex", [("Index", edges.outputs[name]), ("Value", beside)],
                                       data_type="INT", domain="EDGE"), 1, "EQUAL", "INT"))
        count = n.math("ADD", count, cut)
        way = n.vector("SUBTRACT", at(position, b), at(position, a))
        out = n.vector("ADD", out, n.scaled(n.vector("NORMALIZE", n.vector("CROSS_PRODUCT", way, normal)), cut))
        if uv:
            drawn = n.vector("SUBTRACT", at(pattern, b), at(pattern, a))
            size = n.math("DIVIDE", hand, n.add("ShaderNodeVectorMath", [(0, way)], operation="LENGTH").outputs["Value"])
            on_uv = n.vector("ADD", on_uv, n.scaled(n.vector("CROSS_PRODUCT", drawn, (0.0, 0.0, 1.0)), n.times(size, cut)))
    yield
    # Counted on the corners, and only then handed to the points: a point gets the
    # mean of its corners, so how many cut sides they have goes along.
    rows = [(_OUTWARD, out, "FLOAT_VECTOR"), (_HALF, count, "FLOAT")] + ([(_ON_UV, on_uv, "FLOAT_VECTOR")] if uv else [])
    for name, value, kind in rows:
        shape = n.store(shape, name, value, kind, "CORNER")
    for name, _value, kind in rows:
        shape = n.store(shape, name, n.named(name, kind), kind, "POINT")
    if uv:
        each = n.math("DIVIDE", 1.0, n.math("MAXIMUM", n.named(_HALF, "FLOAT"), 1e-6))
        shape = n.store(shape, _ON_UV, n.scaled(n.named(_ON_UV, "FLOAT_VECTOR"), each), "FLOAT_VECTOR", "POINT")
    n.group.links.new(shape, end.inputs[0])
    return n.group


def _turned_rim_nodes_steps(uv, inside):
    """Steps that build the group that makes the cloth as thick as its plies and its layers along
    a turned edge, and rounds the cut edges: a turned one to a half circle, a plain
    one to a low dome, which gets the material of the edges. The pattern *uv* runs on
    round them. The cloth is turned to the inside, so most of the thickness goes there,
    and to the other side where the piece is turned over and shows its inside.
    *inside* is 1 when the faces look to the outside, and -1 when they look in."""
    n = _Nodes("Finished View Turned Rim")
    whole = n.socket("INPUT").outputs[0]
    end = n.socket("OUTPUT")
    middle, faces = n.named(_MID, "FLOAT_VECTOR"), n.named(_FACES, "FLOAT_VECTOR")
    far, wide = n.named(_TO_TURN, "FLOAT"), n.named(_TURN_WIDE, "FLOAT")
    is_turned = n.compare(wide, 0.0, "GREATER_THAN")
    # The step at its end lies on the side the cloth is turned to. Where an edge changes
    # sides it shows on both faces, and a single triangle would stand out as a shard: so
    # it takes a few there. Everywhere else it is as narrow as in cloth.
    ends = n.add("GeometryNodeInputMeshEdgeVertices")
    span = n.out("ShaderNodeVectorMath", [(0, ends.outputs["Position 1"]), (1, ends.outputs["Position 2"])], operation="DISTANCE")
    span = n.out("GeometryNodeFieldOnDomain", [("Value", span)], data_type="FLOAT", domain="EDGE")
    span = n.out("GeometryNodeBlurAttribute", [("Value", span), ("Iterations", 6), ("Weight", 1.0)], data_type="FLOAT")
    yield
    side = n.named(_TURN_SIDE, "FLOAT")
    spread = n.times(_SPREAD, n.math("SUBTRACT", 1.0, n.math("POWER", side, 4.0)))
    crisp = n.math("SUBTRACT", wide, _STEP)
    full = n.math("MAXIMUM", n.math("MINIMUM", crisp, _STEP), n.math("SUBTRACT", wide, n.times(span, spread)))
    here = n.times(n.ramp(far, wide, n.math("MINIMUM", crisp, full)), n.number(is_turned))
    yield
    layers = n.math("ADD", 1.0, n.times(here, n.math("SUBTRACT", n.named(_TURN_LAYERS, "FLOAT"), 1.0)))
    off = n.vector("SUBTRACT", n.out("GeometryNodeInputPosition"), middle)
    shape = n.store(whole, _SIDE, n.math("SIGN", n.add("ShaderNodeVectorMath", [(0, off), (1, faces)], operation="DOT_PRODUCT").outputs["Value"]),
                    "FLOAT", "POINT")
    size = n.times(n.add("ShaderNodeVectorMath", [(0, off)], operation="LENGTH").outputs["Value"], n.named(_PLIES, "FLOAT"))
    shape = n.store(shape, _HALF, n.times(size, layers), "FLOAT", "POINT")
    yield
    # Half of what is added, less what shows outside.
    back = n.times(n.times(size, n.math("SUBTRACT", layers, 1.0)), n.times(n.named(_TURN_SIDE, "FLOAT"), -inside * (1.0 - 2.0 * _SHOWS)))
    shape = n.store(shape, _MID, n.vector("ADD", middle, n.scaled(faces, back)), "FLOAT_VECTOR", "POINT")
    half = n.named(_HALF, "FLOAT")
    side = n.named(_SIDE, "FLOAT")
    shape = n.out("GeometryNodeSetPosition", [("Geometry", shape), ("Position", n.vector("ADD", middle, n.scaled(faces, n.times(side, half))))])
    yield
    # Thickness wrote the faces twice, then those of the rim.
    last = n.add("GeometryNodeAttributeStatistic", [("Geometry", shape), ("Attribute", n.named(_FACE, "INT"))],
                 data_type="FLOAT", domain="FACE").outputs["Max"]
    rim = n.compare(n.out("GeometryNodeInputIndex"), n.times(n.math("ADD", last, 1.0), 2.0), "GREATER_EQUAL")
    shape = n.store(shape, _RIM, rim, "BOOLEAN", "FACE")
    shape = n.store(shape, _FOLDED, n.logic("AND", is_turned, n.compare(far, 1e-5, "LESS_THAN")), "BOOLEAN", "FACE")
    parts = n.add("GeometryNodeSeparateGeometry", [("Geometry", shape), ("Selection", n.named(_RIM, "BOOLEAN"))], domain="FACE")
    # Where a turned edge goes on as a plain one, the one shape runs into the other.
    edges = n.store(parts.outputs["Selection"], _DOME, n.out("GeometryNodeSwitch", [
        ("Switch", n.named(_FOLDED, "BOOLEAN")), ("False", _CUT), ("True", 1.0)], input_type="FLOAT"), "FLOAT", "FACE")
    edges = n.store(edges, _DOME, n.named(_DOME, "FLOAT"), "FLOAT", "POINT")
    yield
    # As one vector: between two points the rim is then as straight as the face it
    # meets, also where the thickness changes, and no slit opens.
    edges = n.store(edges, _FACES, n.scaled(faces, half), "FLOAT_VECTOR", "POINT")
    fine = n.finer(edges, 2, whole)
    # From the front, 0, over the edge to the back, half a turn.
    turn = n.times(n.math("SUBTRACT", 1.0, side), 0.5 * np.pi)
    dome = n.named(_DOME, "FLOAT")
    front = n.scaled(faces, n.math("COSINE", turn))
    outward = n.vector("NORMALIZE", n.named(_OUTWARD, "FLOAT_VECTOR"))
    out = n.scaled(outward, n.math("SINE", turn))
    if uv:
        # From both sides to the middle of the rim: a collar turned over shows its back.
        run = n.times(half, n.math("MINIMUM", turn, n.math("SUBTRACT", np.pi, turn)))
        on = n.vector("ADD", n.named(uv, "FLOAT_VECTOR"), n.scaled(n.named(_ON_UV, "FLOAT_VECTOR"), run))
        fine = n.store(fine, uv, on, "FLOAT2", "CORNER")
    yield
    # The flatter the dome, the more its sides look the way the cloth does.
    look = n.vector("NORMALIZE", faces)
    flat = n.scaled(look, n.times(n.math("COSINE", turn), dome))
    fine = n.store(fine, _ROUND, n.vector("ADD", flat, out), "FLOAT_VECTOR", "POINT")
    place = n.vector("ADD", front, n.scaled(out, n.times(dome, half)))
    fine = n.out("GeometryNodeSetPosition", [("Geometry", fine), ("Position", n.vector("ADD", middle, place))])
    painted = [n.out("GeometryNodeSetMaterial", [("Geometry", fine), ("Selection", n.logic("NOT", n.named(_FOLDED, "BOOLEAN")))])]
    cut = n.add("GeometryNodeSeparateGeometry", [("Geometry", edges), ("Selection", n.named(_FOLDED, "BOOLEAN"))], domain="FACE").outputs["Inverted"]
    for way in (1.0, -1.0):
        yield
        # A copy of the rim laid on the face: one side stays at the edge.
        inward = n.times(n.math("SUBTRACT", 1.0, n.times(side, way)), 0.5 * _LAPS)
        lap = n.store(cut, uv, n.vector("SUBTRACT", n.named(uv, "FLOAT_VECTOR"), n.scaled(n.named(_ON_UV, "FLOAT_VECTOR"), inward)),
                      "FLOAT2", "CORNER") if uv else cut
        lap = n.store(lap, _ROUND, n.scaled(look, way), "FLOAT_VECTOR", "POINT")
        # Lifted all along: at the edge the dome is below it.
        up = n.scaled(n.vector("ADD", faces, n.scaled(look, _LIES)), way)
        place = n.vector("SUBTRACT", n.vector("ADD", middle, up), n.scaled(outward, inward))
        lap = n.out("GeometryNodeSetPosition", [("Geometry", lap), ("Position", place)])
        painted.append(n.out("GeometryNodeSetMaterial", [("Geometry", n.out("GeometryNodeFlipFaces", [("Mesh", lap)]))]))
    yield
    for k, shape in enumerate(painted):                 # ``update_look`` sets the material
        shape.node.name = f"Edge {k}"
    both = n.add("GeometryNodeJoinGeometry")
    for shape in painted:
        n.group.links.new(shape, both.inputs[0])
    # Without a material the cloth goes round its edges, and nothing is laid on it.
    drawn = n.add("GeometryNodeSwitch", [("False", fine), ("True", both.outputs[0])], input_type="GEOMETRY")
    drawn.name = "Has Edge"
    both = n.add("GeometryNodeJoinGeometry")
    for shape in (drawn.outputs[0], parts.outputs["Inverted"]):
        n.group.links.new(shape, both.inputs[0])
    n.finish(end, whole, both.outputs[0], [_FACE, _MID, _OUTWARD, _PLIES])
    return n.group


def _turned_shade_nodes():
    """The group that lights the rim as one round surface with the cloth."""
    n = _Nodes("Finished View Turned Shade")
    whole = n.socket("INPUT").outputs[0]
    end = n.socket("OUTPUT")
    way = n.out("GeometryNodeSwitch", [("Switch", n.named(_RIM, "BOOLEAN")), ("False", n.add("GeometryNodeInputNormal").outputs["Normal"]),
                                       ("True", n.named(_ROUND, "FLOAT_VECTOR"))], input_type="VECTOR")
    shape = n.out("GeometryNodeSetMeshNormal", [("Mesh", whole), ("Custom Normal", way)], mode="FREE", domain="CORNER")
    n.finish(end, whole, shape, [_RIM, _ROUND])
    return n.group


def _groove_nodes(width):
    """The group that presses the seams in, as two rolled edges that meet. The
    bevel gave each point of a seam others beside it, up to *width* away."""
    n = _Nodes("Finished View Seam Groove")
    whole = n.socket("INPUT").outputs[0]
    end = n.socket("OUTPUT")
    on = n.named(_TOUCHED, "FLOAT")
    if _bevel_node():
        ends = n.add("GeometryNodeInputMeshEdgeVertices")
        # Not of an edge that is only rounded.
        begins = n.out("GeometryNodeFieldAtIndex", [("Index", ends.outputs["Vertex Index 1"]), ("Value", on)],
                       data_type="FLOAT", domain="POINT")
        middle = n.logic("AND", n.named(_MIDDLE, "BOOLEAN"), n.compare(begins, 0.0, "GREATER_THAN"))
    else:
        # 1 on the seam itself, and less at the points the bevel laid beside it.
        ends = n.add("GeometryNodeInputMeshEdgeVertices")
        middle = n.logic("AND", *(n.compare(n.out("GeometryNodeFieldAtIndex", [("Index", ends.outputs[k]), ("Value", on)],
                                                  data_type="FLOAT", domain="POINT"), 0.9999, "GREATER_THAN") for k in (0, 1)))
    line = n.out("GeometryNodeMeshToCurve", [("Mesh", whole), ("Selection", middle)])
    line = n.out("GeometryNodeCurveToMesh", [("Curve", line)])
    away = n.add("GeometryNodeProximity", [(0, line)], target_element="EDGES").outputs["Distance"]
    near = n.out("ShaderNodeMapRange", [("Value", away), ("From Min", width), ("From Max", 0.0)])
    # The rim of a turned edge has no groove, so it ends just before.
    near = n.times(near, n.ramp(n.named(_TO_TURN, "FLOAT"), 0.0, _STEP))
    normal = n.add("GeometryNodeInputNormal").outputs["Normal"]
    shape = n.out("GeometryNodeSetPosition", [
        ("Geometry", whole), ("Selection", n.compare(on, 0.0, "GREATER_THAN")),
        ("Offset", n.out("ShaderNodeVectorMath", [(0, normal), ("Scale", n.times(n.times(near, near), -_DEEP * width))],
                         operation="SCALE"))])
    n.finish(end, whole, shape, [_TOUCHED, _MIDDLE] if _bevel_node() else [_TOUCHED])
    return n.group


@member_index()
def _sewn_pairs(scene) -> list:
    """``(pair, seams, source, target)`` of each pair with seams between cloth."""
    out = []
    for pair in get_addon_data(scene).state.merge_pairs:
        seams = seam_ops.read_seams(pair)
        if seams:
            source, target = seam_ops.pair_roles(scene, pair)
            if source is not None:
                out.append((pair, seams, source, target))
    return out


def _sewn_names(scene) -> list:
    """The names of the two pieces of each of :func:`_sewn_pairs`."""
    return [(a.name, b.name) for _pair, _seams, a, b in _sewn_pairs(scene)]


def sewn_garment(scene, objects) -> list:
    """The names of the pieces sewn to *objects*, directly or through others;
    of every sewn piece when none of *objects* is one."""
    return finished.connected(_sewn_names(scene), [obj.name for obj in objects])


def is_sewn(scene, piece) -> bool:
    """Whether a seam joins *piece* to cloth."""
    return any(piece in pair[2:] for pair in _sewn_pairs(scene))


@member_index()
def _unsewn(scene, pairs=None) -> list:
    """``(piece, with_garment)`` of each cloth of a Shell group that no seam
    joins: whether its group holds sewn pieces too, as a belt's does. *pairs*:
    :func:`_sewn_names`, when they are known."""
    from ..core.uuid_registry import get_object_by_uuid

    sewn, out = {name for pair in (_sewn_names(scene) if pairs is None else pairs) for name in pair}, []
    for group in iterate_active_object_groups(scene):
        if group.object_type != "SHELL":
            continue
        pieces = [get_object_by_uuid(a.uuid) for a in group.assigned_objects if a.included]
        pieces = [o for o in pieces if o is not None and o.type == "MESH" and scene.objects.get(o.name) is o]
        near = any(o.name in sewn for o in pieces)
        out += [(o, near) for o in pieces if o.name not in sewn]
    return out


@member_index()
def _pieces_to_show(scene, objects) -> tuple:
    """``(sewn, alone, asked)``, the names of what a view of *objects* shows: the
    garments they are sewn into, and those that no seam joins. Without *objects*,
    every sewn piece, and the cloth in the groups with them. *asked*: the names of
    *objects*; what keeps one of them from being shown is an error."""
    pairs = _sewn_names(scene)
    unsewn = _unsewn(scene, pairs)
    named = {obj.name for obj in objects}
    alone = [o.name for o, _near in unsewn if o.name in named]
    every = finished.connected(pairs, [])
    if named & set(every) or alone:
        return (finished.connected(pairs, named) if named & set(every) else []), alone, named
    return every, [o.name for o, near in unsewn if near] if every else [], set()


def _joined_seams(scene, names, alone=()):
    """:func:`_joined_seams_steps` run to its end."""
    return drain(_joined_seams_steps(scene, names, alone))


def _joined_seams_steps(scene, names, alone=()):
    """:func:`_seams_told`, with the index of the pieces kept for a slice."""
    return (yield from sliced(_seams_told(scene, names, alone), member_index))


def _seams_told(scene, names, alone):
    """Steps that tell what the seams of the pieces *names* join, as a dict: ``objects`` by
    name, their ``flats`` and ``borders``, the ``pairs`` of vertices that meet,
    the ``shares`` of each vertex in where they do (``finished.shares``), the
    two ``runs`` of each joined seam as ``(name, vertices)``,
    the names of the pieces ``turned`` inside out against the rest, those
    ``folded_back`` onto it at a seam, as a flap is, and how
    many seams are ``joined`` and how many are left as ``layers`` because a run
    of theirs is not on a cut edge. The pieces *alone* are in it too, with no seam."""
    objects, flats, borders, ways, shares, runs = {}, {}, {}, {}, {}, []
    pairs, facing, folds, joined, layers = [], [], [], 0, 0
    tied = []

    def know(obj):
        if obj.name not in objects:
            flats[obj.name] = seam_ops._piece_arrays(scene, obj)[1]
            objects[obj.name] = obj
            shares[obj.name] = np.ones(len(obj.data.vertices), dtype=np.float32)
            borders[obj.name], ways[obj.name] = finished.boundary(*_mesh_arrays(obj))

    # What is read of the pairs is read at once: their collection may move under a yield.
    sewn = [(seam_ops.seam_problem(scene, pair), pair.weld, seams, source, target)
            for pair, seams, source, target in _sewn_pairs(scene) if source.name in names]
    yield
    for problem, weld, seams, source, target in sewn:
        yield
        if problem:
            raise ValueError(problem)
        know(source)
        know(target)
        for seam in seams:
            a, b = seam["a"], seam["b"][::-1] if seam["reverse"] else seam["b"]
            if not (finished.on_cut_edge(a, borders[source.name])
                    and finished.on_cut_edge(b, borders[target.name])):
                layers += 1
                continue
            if "at" in seam:
                # A pleated edge lies on the band's edge: its layers are not
                # joined to each other, and the band is not drawn to them.
                flat_a = flats[source.name][a]
                ties = seam_math.match(flat_a, flats[target.name][b], at=seam["at"])
                over = seam_math.layers(seam["at"], ties[0], b[0] == b[-1])
                tied += [((source.name, a[i]), (target.name, b[k]), (target.name, b[k + 1]), float(t), int(count))
                         for i, k, t, count in zip(*ties, over)]
                facing.append((source.name, target.name,
                               finished.run_way(a, ways[source.name]) * finished.run_way(b, ways[target.name]) < 0))
                folds.append((source.name, target.name, True))
                joined += 1
                continue
            last = len(b) - 1
            notches = [(i, last - j if seam["reverse"] else j) for i, j in seam["notches"]]
            flat_b = flats[target.name][b]
            ties = seam_math.match(flats[source.name][a], flat_b, notches,
                                   ease=seam["ease"], power=seam["ease_power"])
            pairs += [((source.name, a[i]), (target.name, b[j]), slack)
                      for i, j, slack in finished.partners(*ties, flat_b)]
            for name, run, part in zip((source.name, target.name), (a, b),
                                       finished.shares(flats[source.name][a], flat_b)):
                shares[name][run] = np.minimum(shares[name][run], part)
            runs.append(((source.name, a), (target.name, b)))
            facing.append((source.name, target.name,
                           finished.run_way(a, ways[source.name]) * finished.run_way(b, ways[target.name]) < 0))
            folds.append((source.name, target.name, not _folds_back(weld, seam)))
            joined += 1
    for name in alone:
        know(scene.objects[name])
        yield
    sizes = {n: len(o.data.polygons) for n, o in objects.items()}
    turned = finished.inside_out(sizes, facing)
    return {"objects": objects, "flats": flats, "borders": borders, "pairs": pairs, "shares": shares, "runs": runs, "tied": tied,
            "turned": turned, "folded_back": finished.inside_out(sizes, folds), "joined": joined, "layers": layers}


def _mesh_arrays(obj):
    if obj.is_evaluated:                    # its mesh is the one to show
        return _arrays(obj.data)
    # Its attributes are read many times faster than its edges and corners.
    with edit_sync.edited_mesh(obj) as mesh:
        return _arrays(mesh)


def _arrays(mesh) -> tuple:
    return edge_vertex_indices(mesh).ravel(), loop_edge_indices(mesh), loop_vertex_indices(mesh)


def _face_corners(obj) -> tuple:
    """The vertices round the faces of *obj*, one face after the other, and where each starts."""
    starts = np.empty(len(obj.data.polygons), dtype=np.int32)
    obj.data.polygons.foreach_get("loop_start", starts)
    return _mesh_arrays(obj)[2], starts


def _parts(obj):
    """The number of the loose part each vertex of *obj* is in. Parts may lie on
    one another in the pattern."""
    return drain(_parts_steps(obj))


def _parts_steps(obj):
    """Steps of :func:`_parts`."""
    edges = _mesh_arrays(obj)[0].reshape(-1, 2)
    count = len(obj.data.vertices)

    def numbered():
        label = np.arange(count)
        label[edges] = pattern_islands(edges, count)[:, None]
        return label

    return (yield from _kept_steps(obj, "parts", (edges, np.array(count)), numbered, count))


def _folded_over(obj) -> list:
    """The edges *obj* is folded over at, as vertex pairs."""
    fold = obj.data.attributes.get(fold_lines.ATTRIBUTE)
    if fold is None:
        return []
    angles = np.empty(len(obj.data.edges), dtype=np.float32)
    fold.data.foreach_get("value", angles)
    edges = _mesh_arrays(obj)[0].reshape(-1, 2)[np.abs(angles) > _TURNS_OVER]
    return [(int(min(e)), int(max(e))) for e in edges]


def _show_only_in(pieces) -> None:
    """Leave *pieces* out of the render and mute what the view stands in for,
    and keep on each how it was."""
    for obj in pieces:
        muted = {m.name: [m.show_viewport, m.show_render] for m in obj.modifiers if m.type in _STANDS_IN_FOR}
        obj[PIECE] = json.dumps({"hide_render": obj.hide_render, "modifiers": muted,
                                 "drawn": [obj.instance_type, obj.show_instancer_for_viewport]})
        obj.hide_render = True
        for name in muted:
            obj.modifiers[name].show_viewport = obj.modifiers[name].show_render = False


def _show_again(scene, but=()) -> bool:
    """Put every piece *but* those back as :func:`_show_only_in` found it. Whether
    there was one: a view deleted by hand leaves its pieces to this."""
    held = [obj for obj in scene.objects if PIECE in obj and obj not in but]
    for obj in held:
        was = json.loads(obj[PIECE])
        obj.hide_render = was["hide_render"]
        for name, (viewport, render) in was["modifiers"].items():
            mod = obj.modifiers.get(name)
            if mod is not None:
                mod.show_viewport, mod.show_render = viewport, render
        if "drawn" in was:              # a view of an older version drew its pieces
            _write_drawn(obj, *was["drawn"])
        del obj[PIECE]
    return bool(held)


def _write_drawn(obj, kind, shown) -> None:
    if obj.instance_type != kind:
        obj.instance_type = kind
    if obj.show_instancer_for_viewport != shown:
        obj.show_instancer_for_viewport = shown


def draw_pieces(scene) -> None:
    """Draw a piece in the viewport only where the view does not stand in for it:
    the view is off or gone, or the piece is being edited. Hidden with the eye it
    could not be selected or edited. So it becomes the instancer of nothing, which
    Blender can leave undrawn. The children of a piece would be its instances, so
    a piece that has some stays drawn."""
    held = [obj for obj in scene.objects if PIECE in obj]
    if not held:
        return
    layer = bpy.context.view_layer if bpy.context.scene == scene else scene.view_layers[0]
    stands_for = {obj for view in finished_views(scene) if view.visible_get(view_layer=layer) for obj in _pieces_of(view)}
    parents = {obj.parent for obj in scene.objects}
    for obj in held:
        was = json.loads(obj[PIECE])
        if "drawn" not in was:
            continue
        kind, shown = was["drawn"]
        if obj in stands_for and obj.mode == "OBJECT" and obj not in parents:
            kind, shown = "VERTS" if kind == "NONE" else kind, False
        _write_drawn(obj, kind, shown)


def _refuse_linked(pieces) -> None:
    """Blender drops a property written on a linked object, or on an override
    of one, when it saves: the piece could not be shown again as it was."""
    for obj in pieces:
        if obj.library is not None or obj.override_library is not None:
            raise ValueError(iface_(
                "'{name}' is linked from another .blend, which does not keep how it was shown. Make it local first"
            ).format(name=obj.name))


# The modifiers that move the points of a mesh, or write on it, and leave their number.
_KEEPS_POINTS = _STANDS_IN_FOR | {
    "ARMATURE", "CAST", "CLOTH", "COLLISION", "CORRECTIVE_SMOOTH", "CURVE", "DATA_TRANSFER", "DISPLACE", "DYNAMIC_PAINT",
    "HOOK", "LAPLACIANDEFORM", "LAPLACIANSMOOTH", "LATTICE", "MESH_CACHE", "MESH_DEFORM", "NORMAL_EDIT", "SHRINKWRAP",
    "SIMPLE_DEFORM", "SMOOTH", "SOFT_BODY", "SURFACE", "SURFACE_DEFORM", "UV_PROJECT", "UV_WARP", "VERTEX_WEIGHT_EDIT",
    "VERTEX_WEIGHT_MIX", "VERTEX_WEIGHT_PROXIMITY", "WARP", "WAVE", "WEIGHTED_NORMAL"}


def _pieces_of_other_points(pieces, old) -> dict:
    """Why a piece cannot be sewn, by name: :func:`_has_other_points` of each that has
    a modifier which could add points, as the view will show it. *old*: the view that is
    about to be replaced and is not drawn before that, or None. It reads the pieces, and
    building it again for this costs as much as a playback step of a large garment."""
    lost = {}
    idle = [] if old is None else [(mod, mod.show_viewport) for mod in old.modifiers]
    unsure = [obj for obj in pieces if any(mod.type not in _KEEPS_POINTS for mod in obj.modifiers)]
    # What the view stands in for adds points, and will be off.
    idle += [(mod, True) for obj in unsure for mod in obj.modifiers if mod.type in _STANDS_IN_FOR and mod.show_viewport]
    for mod, _shown in idle:
        mod.show_viewport = False
    try:
        bpy.context.view_layer.update()
        for obj in unsure:
            if _has_other_points(obj):
                lost[obj.name] = iface_(
                    "A modifier of '{name}' adds or removes vertices, so its seams cannot be joined. "
                    "Apply it or turn it off"
                ).format(name=obj.name)
    finally:
        for mod, shown in idle:
            mod.show_viewport = shown
    return lost


def _has_other_points(obj) -> bool:
    """Whether a modifier of *obj* adds or removes points, which leaves its seams without
    the vertices they were sewn at."""
    # In Edit Mode only ``to_mesh`` has the points: ``data`` has none there.
    shown = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    points = len(shown.to_mesh().vertices)
    shown.to_mesh_clear()
    return points != len(obj.data.vertices)


def _folds_back(weld, seam) -> bool:
    """Whether *seam*, of a pair joined by *weld*, holds one piece folded back over the other."""
    return bool(weld) and abs(seam.get("fold_angle", 0.0)) > 90.0


def _seams_mark(scene, names) -> int:
    """A number that changes with the seams of the pieces *names*, or 0 when
    they have none left (a baked garment keeps its view)."""
    # Neither the ties nor the points of the view depend on how far a seam folds
    # and on how its allowances lie, but a piece folded back onto the cloth is
    # seen from its other side.
    def text(pair):
        if '"fold_angle"' not in pair.seams_json and '"allowance"' not in pair.seams_json:
            return pair.seams_json
        seams = json.loads(pair.seams_json)
        back = "".join(str(k) for k, seam in enumerate(seams) if _folds_back(pair.weld, seam))
        return json.dumps([{k: v for k, v in seam.items() if k not in ("fold_angle", "allowance")} for seam in seams],
                          separators=(",", ":")) + back

    texts = [
        pair.object_a_uuid + pair.object_b_uuid + text(pair)
        for pair, _seams, a, b in _sewn_pairs(scene) if a.name in names or b.name in names]
    return zlib.crc32("".join(texts).encode()) or 1 if texts else 0


def _viewed(view) -> list:
    """The pieces *view* reads, each with the numbers of its points and faces
    the view was made for. A deleted piece is None."""
    group = view.modifiers["Sew"].node_group if "Sew" in view.modifiers else None
    made = json.loads(view[MARK])["pieces"]
    # Asked for by name, Blender looks through all nodes for each.
    nodes = {node.name: node for node in group.nodes} if group else {}
    return [(nodes[f"Piece {k}"].inputs["Object"].default_value if group else None, *counts)
            for k, counts in enumerate(made)]


def _pieces_of(view) -> list:
    """The pieces *view* shows and that are still there."""
    return [obj for obj, *_counts in _viewed(view) if obj is not None]


def finished_views(scene) -> list:
    """The finished views of *scene*, one for each garment, by name."""
    return sorted((o for o in scene.objects if o.get(MARK)), key=lambda o: o.name)


def finished_view(scene, piece=None):
    """The finished view that shows *piece*, or None. Without *piece* the first."""
    return next((view for view in finished_views(scene) if piece is None or piece in _pieces_of(view)), None)


def shown_view(context):
    """The finished view the panel shows: that of the active piece, else the first."""
    active = active_object(context)
    return active is not None and finished_view(context.scene, active) or finished_view(context.scene)


def firm_pieces(scene, view=None) -> list:
    """The names of the pieces the seams of *view*, or of any view, close on."""
    out = []
    for one in finished_views(scene) if view is None else [view]:
        pieces = _viewed(one)
        out += [pieces[k][0].name for k in json.loads(one[MARK]).get("firm", ()) if pieces[k][0] is not None]
    return out


def inward_pieces(view) -> list:
    """The numbers of the pieces of *view* whose faces look to the inside of the garment."""
    return json.loads(view[MARK]).get("inward", [])


def is_shown(scene) -> bool:
    """Whether there is a view, or pieces still changed for one deleted by hand."""
    return any(MARK in obj or PIECE in obj for obj in scene.objects)


def view_problem(scene, view=None) -> str:
    """Why *view*, or the first of the finished views, no longer shows the garment
    as it is sewn, or ""."""
    shown = {obj for one in finished_views(scene) for obj in _pieces_of(one)}
    if any(PIECE in obj and obj not in shown for obj in scene.objects):
        return iface_("The finished view was deleted, and its pieces do not render")
    view = view or finished_view(scene)
    if view is None:
        return ""
    names = set()
    for obj, points, faces in _viewed(view):
        if obj is None or scene.objects.get(obj.name) is not obj:
            return iface_("A piece was deleted since the finished view was made")
        if (len(obj.data.vertices), len(obj.data.polygons)) != (points, faces):
            return iface_("The mesh of '{name}' changed since the finished view was made").format(name=obj.name)
        names.add(obj.name)
    now = _seams_mark(scene, names)
    if now and now != json.loads(view[MARK])["seams"]:
        return iface_("The seams changed since the finished view was made")
    return ""


def _tell_fastened(scene) -> None:
    """Let what is fastened to the pieces lie on the view there is now."""
    from . import fasten_ops

    fasten_ops.follow_view(scene)


# What was last made of each piece, ``{(session_uid, what): (digest, made)}``, and with
# the *what* "lines" ``{digest: distances}`` (:func:`_lines_of`).
# Every change of the look asks for all of it again, on each step of a dragged
# slider, and working it out is most of the time that takes, so each is kept
# under a digest of all it is made of.
_made: dict = {}


def _kept(obj, what, inputs, make):
    """``make()``, kept for *obj* as long as the arrays *inputs* are the same."""
    return drain(_kept_steps(obj, what, inputs, make, 0))


def _kept_steps(obj, what, inputs, make, size):
    """Steps of :func:`_kept`, whose ``make()`` reads *size* elements and nothing of Blender."""
    key, slot = _digest(inputs), (obj.session_uid, what)
    held = _made.get(slot)
    if held is None or held[0] != key:
        held = _made[slot] = (key, (yield from in_thread(make, size)))
    return held[1]


def _digest(arrays) -> bytes:
    digest = hashlib.blake2b(digest_size=16)
    for a in arrays:
        digest.update(f"{a.dtype.str}{a.shape}".encode())
        digest.update(np.ascontiguousarray(a))
    return digest.digest()


# The most lines of a piece whose distances :func:`_lines_of` keeps.
_LINES = 8


def _lines_of(obj):
    """``finished._to_lines`` for the piece *obj*, which keeps what it measured last: how wide a
    turned edge is and how many layers it has change nothing of how far each point is from it,
    and both ``finished.turned`` and ``finished.strips`` ask for that."""
    held = _made.setdefault((obj.session_uid, "lines"), {})

    def to_lines(*of):
        key = _digest(of)
        far = held.pop(key, None)
        if far is None:
            far = finished._to_lines(*of)
            while len(held) >= _LINES:
                del held[next(iter(held))]
        held[key] = far                         # the last one asked for stays the longest
        return far

    return to_lines


def _nearness_steps(objects, flats, borders, runs, points, folded):
    """Steps that give ``finished.nearness`` of the pieces *objects*, kept as long as all it is
    made of stays: a view made again for another look or a firm edge has the
    same cloth and the same seams."""
    names = list(objects)
    parts = {}
    for n, o in objects.items():
        parts[n] = yield from _parts_steps(o)
        yield
    inputs = [a for n in names for a in (flats[n], parts[n], points[n], np.array(sorted(borders[n]), dtype=np.int64),
                                          np.array(folded[n], dtype=np.int64))]
    inputs += [a for run in runs for name, vertices in run
               for a in (np.array(names.index(name)), np.asarray(vertices, dtype=np.int64))]

    def measured():
        near = finished.nearness(flats, parts, borders, runs, points, folded)
        return [near[n] for n in names]           # by place: a piece may be renamed

    yield
    # A piece is measured to each of its runs by itself.
    size = sum(map(len, parts.values())) + sum(len(flats[name]) for run in runs for name, _vertices in run)
    every = yield from _kept_steps(objects[names[0]], "nearness", inputs, measured, size)
    return dict(zip(names, every))


def _made_facing(obj, flat, tri, islands, free, weights) -> np.ndarray:
    """The painted *weights* of a piece evened out and ended at one distance from
    its *free* edges (``core.finished``)."""
    return _kept(obj, "facing", (flat, tri, islands, free, weights), lambda: np.array(finished.along_edges(
        flat, tri, islands, free, weights, finished.evened(flat, tri, weights)), dtype=np.float32))


def _read_facing(scene, view, name) -> None:
    """Keep in *view* how much each vertex is in the group *name*, evened out."""
    if _FACING not in view.data.attributes:             # a view of an older version
        return
    rows, sewn = [], None
    for obj, points, _faces in _viewed(view):
        weights = np.zeros(points, dtype=np.float32)
        rows.append(weights)
        group = obj.vertex_groups.get(name) if obj is not None and name else None
        if group is None or len(obj.data.vertices) != points:
            continue
        for v in obj.data.vertices:
            weights[v.index] = next((g.weight for g in v.groups if g.group == group.index), 0.0)
        obj.data.calc_loop_triangles()
        tri = np.empty(3 * len(obj.data.loop_triangles), dtype=np.int32)
        obj.data.loop_triangles.foreach_get("vertices", tri)
        flat, tri = seam_ops._piece_arrays(scene, obj)[1], tri.reshape(-1, 3)
        sewn = _sewn_pairs(scene) if sewn is None else sewn
        free = np.array(turn_edge_ops.free_edges(scene, obj, sewn), dtype=np.int64).reshape(-1, 2)
        weights[:] = _made_facing(obj, flat, tri, _parts(obj), free, weights)
    _keep(view, _FACING, rows)


def _keep(view, name, rows) -> None:
    """Write the values *rows* of the pieces to the mesh of *view* if they differ."""
    held = view.data.attributes[name].data
    now, was = np.concatenate(rows).astype(np.float32), np.empty(len(held), dtype=np.float32)
    held.foreach_get("value", was)
    if not np.array_equal(now, was):
        held.foreach_set("value", now)
        view.data.update_tag()


def _read_turned(scene, view, strips=None) -> bool:
    """Keep in *view* where its pieces are more than one layer: along turned edges,
    and along seams with an allowance. Whether there are any. *strips*:
    ``seam_ops.seam_strips``, when they are known."""
    if _TURN_SIDE not in view.data.attributes:          # a view of an older version keeps what it shows
        held = view.data.attributes.get(_TURN_WIDE)
        return held is not None and any(each.value for each in held.data)
    rows, strips = [], seam_ops.seam_strips(scene) if strips is None else strips
    for obj, points, _faces in _viewed(view):
        row = np.full(points, finished.FAR), np.zeros(points), np.ones(points), np.ones(points)
        if obj is not None and len(obj.data.vertices) == points:
            edges, wide, layers, _stiff = turn_edge_ops.read(obj)
            sewn = strips.get(obj.name, ())
            if len(edges) or sewn:
                flat, parts = seam_ops._piece_arrays(scene, obj)[1], _parts(obj)
            if len(edges):
                of = flat, parts, edges, wide, layers
                row = _kept(obj, "turned", (*of, np.array(finished.CHANGES)), lambda: finished.turned(*of, _lines_of(obj)))
            if sewn:
                each = [len(strip[0]) for strip in sewn]
                along = (flat, parts, np.concatenate([strip[0] for strip in sewn]),
                         *(np.repeat([strip[k] for strip in sewn], each).astype(np.float64) for k in (1, 2)))
                seamed = _kept(obj, "turned seams", (*along, np.array(finished.CHANGES)), lambda: finished.turned(*along, _lines_of(obj)))
                row = finished.with_seams(row, seamed, _STEP)
        rows.append(row)
    points = np.empty(len(view.data.vertices), dtype=np.int32)
    view.data.attributes[_POINT].data.foreach_get("value", points)
    joined = finished.one_each(points, [np.concatenate(column) for column in zip(*rows)])
    for name, values in zip((_TO_TURN, _TURN_WIDE, _TURN_LAYERS, _TURN_SIDE), joined):
        _keep(view, name, [values])
    return any(row[1].any() for row in rows)


def _read_strips(scene, view, strips=None) -> None:
    """Keep in *view* what a material reads of the layers of cloth (``_TOLD``). *strips* as
    for :func:`_read_turned`."""
    if STRIP_DEPTH not in view.data.attributes:         # a view of an older version
        return
    rows, sewn = [], seam_ops.seam_strips(scene) if strips is None else strips
    for obj, points, _faces in _viewed(view):
        row = []
        whole = obj is not None and len(obj.data.vertices) == points
        found = ([turn_edge_ops.read(obj)[:3]], [
            (strip[0], *(np.full(len(strip[0]), float(strip[k])) for k in (1, 2))) for strip in sewn.get(obj.name, ())]) if whole else ((), ())
        for what, kind in zip(("strips", "strip seams"), found):
            edges, wide, layers = (np.concatenate(column) for column in zip(*kind)) if kind else ((), (), ())
            if not len(edges):
                row += np.full(points, -finished.FAR), np.ones(points)
                continue
            of = seam_ops._piece_arrays(scene, obj)[1], _parts(obj), edges, wide, layers
            row += _kept(obj, what, of, lambda: finished.strips(*of, _lines_of(obj)))
        rows.append((*row, np.full(points, 1.0 if obj is None else obj.ppf_tailor.plies)))
    for (name, _kind), values in zip(_TOLD, zip(*rows)):
        _keep(view, name, values)


def _read_plies(view) -> bool:
    """Keep in *view* of how many plies each piece is. Whether one has not just 1.
    A point where pieces meet has the mean of theirs."""
    if _PLIES not in view.data.attributes:              # a view of an older version
        return False
    rows = [np.full(points, 1.0 if obj is None else obj.ppf_tailor.plies) for obj, points, _faces in _viewed(view)]
    plies = np.concatenate(rows)
    seam = np.empty(len(plies), dtype=np.int32)
    view.data.attributes[_POINT].data.foreach_get("value", seam)
    mean = np.bincount(seam, plies) / np.maximum(np.bincount(seam), 1)
    _keep(view, _PLIES, [np.where(seam > 0, mean[seam], plies)])
    return bool((plies != 1.0).any())


def settings_of(scene, view) -> dict:
    """What *view* shows and how, as ``add_finished_view`` takes it."""
    pieces = _pieces_of(view)
    look = {name: getattr(view.ppf_finished, name) for name in LOOK}
    return {"objects": [o.name for o in pieces], **look,
            "lining": look["lining"].name if look["lining"] else "",
            "edge": look["edge"].name if look["edge"] else "",
            "firm": firm_pieces(scene, view),
            "plies": {o.name: round(o.ppf_tailor.plies, 4) for o in pieces if o.ppf_tailor.plies != 1.0}}


def shows_all(view) -> bool:
    """Whether *view* was made of all sewn pieces, naming none."""
    return json.loads(view[MARK])["all"]


def _look_of(view) -> dict:
    """The look *view* is set to."""
    return {name: getattr(view.ppf_finished, name) for name in LOOK}


def _write_look(held, look, prefix="") -> None:
    """Set what differs of *look*. Setting any calls :func:`update_look` again."""
    for name, value in look.items():
        if getattr(held, prefix + name) != value:
            setattr(held, prefix + name, value)


def update_look(scene, view=None) -> None:
    """Show *view*, or every view of *scene*, as its look is set and its pieces are."""
    views = finished_views(scene)
    for one in views if view is None else [view]:
        _update_look(scene, one)
    if len(views) == 1:
        # What the next view starts with, when this one is off or deleted.
        _write_look(get_addon_data(scene).state, _look_of(views[0]), "finished_")
    if views:
        _tell_fastened(scene)


def put(owner, **values) -> None:
    """Set what differs of *values* on *owner*, a modifier, node or socket. Blender evaluates the
    whole view again for a value written to it, also for the one it has."""
    for name, value in values.items():
        if getattr(owner, name) != value:
            setattr(owner, name, value)


def _update_look(scene, view) -> None:
    from . import fuzz_ops

    _apply_look(scene, view)
    fuzz_ops.follow(scene, view)


def _apply_look(scene, view) -> None:
    """What :func:`update_look` does for *view*, but for its fibers, which need it in the scene."""
    from . import dent_ops, wear_ops

    look = view.ppf_finished
    dent_ops.tell_look(view)
    if look.wear > 0.0:
        wear_ops.renew(scene, view)
    steps, thickness = look.smoothness, look.thickness
    lined = thickness > 0.0 and look.lining is not None
    _read_facing(scene, view, look.facing if lined else "")
    strips = seam_ops.seam_strips(scene)
    turned = _read_turned(scene, view, strips)
    plied = _read_plies(view)
    _read_strips(scene, view, strips)
    edge = look.edge
    for mod in view.modifiers:
        if mod.name == "Smooth":
            fine = steps + 1 if steps else 0
            if mod.type == "NODES":
                loop_surface.set_level(mod.node_group, steps, fine)
            else:
                put(mod, levels=steps, render_levels=fine)
        elif mod.name == "Even Seams":
            # Each level halves the edges, and evening the same length takes 4 times as many.
            for socket in mod.node_group.nodes["Rounds"].inputs:
                if socket.enabled and socket.name in ("True", "False"):
                    put(socket, default_value=4 ** (steps if socket.name == "True" else steps + 1) if steps else 0)
        elif mod.name == "Thickness":
            put(mod, thickness=thickness, show_viewport=thickness > 0.0, show_render=thickness > 0.0)
        elif mod.name == "Pressed Edge":
            # Of an older view. It rounded folded edges by less than one can see.
            put(mod, show_viewport=False, show_render=False)
        elif mod.name in ("Lining", "Facing Edge"):
            put(mod.node_group.nodes["Lining"].inputs["Material"], default_value=look.lining)
            shown = lined and (mod.name == "Lining" or bool(look.facing))
            put(mod, show_viewport=shown, show_render=shown)
        elif mod.name in ("Seam Sides", "Seam Lines", "Seam Groove"):
            if mod.name == "Seam Sides" and "Seam Lines" in mod.node_group.nodes:
                put(mod.node_group.nodes["Seam Lines"], boolean=look.seam_lines)
                if "Press" in mod.node_group.nodes:     # of a view that still rounds folded edges
                    put(mod.node_group.nodes["Press"].outputs[0], default_value=0.0)
            put(mod, show_viewport=look.seam_lines, show_render=look.seam_lines)
        elif mod.name in ("Turned Sides", "Turned Rim", "Turned Shade"):
            # A plain round edge is too small to see while working, and it slows playback.
            put(mod, show_viewport=thickness > 0.0 and (turned or plied or edge is not None), show_render=thickness > 0.0)
            if mod.name == "Turned Rim" and "Has Edge" in mod.node_group.nodes:
                for node in mod.node_group.nodes:
                    if node.bl_idname == "GeometryNodeSetMaterial":
                        put(node.inputs["Material"], default_value=edge)
                put(mod.node_group.nodes["Has Edge"].inputs["Switch"], default_value=edge is not None)
        elif mod.name == wear_ops.NAME:
            put(mod.node_group.nodes[wear_ops.NAME].outputs[0], default_value=look.wear)
            put(mod, show_viewport=look.wear > 0.0, show_render=look.wear > 0.0)
        elif mod.name in ("Turned Edge", "Cloth Sides"):
            put(mod, show_viewport=thickness > 0.0, show_render=thickness > 0.0)


def has_facing(view) -> bool:
    """Whether a piece of *view* has the vertex group the facing is set to."""
    name = view.ppf_finished.facing
    return not name or any(name in obj.vertex_groups for obj in _pieces_of(view))


def _whose(scene, objects) -> tuple:
    """``(view, sewn, alone, asked)``: the view that shows *objects*, None when
    none does yet, and what it shows from now on, as :func:`_pieces_to_show`.
    A piece is in one view: raises ValueError when they belong in two."""
    names, alone, asked = _pieces_to_show(scene, objects)
    if not asked:
        return None, names, alone, asked
    held = [view for view in finished_views(scene) if {obj.name for obj in _pieces_of(view)} & {*names, *alone}]
    if len(held) > 1:
        raise ValueError(iface_("'{first}' and '{second}' each show some of these pieces. A piece is in one finished view").format(
            first=held[0].name, second=held[1].name))
    if not held:
        return None, names, alone, asked
    view, now, now_alone, own = _again(scene, held[0])
    stray = next((n for n in (*names, *alone) if n not in now and n not in now_alone), None)
    if stray:
        raise ValueError(iface_("'{name}' is not sewn to what '{view}' shows. Finish it alone, or remove that view first").format(
            name=stray, view=view.name))
    return view, now, now_alone, own | asked


def _again(scene, view) -> tuple:
    """What :func:`_whose` returns, for *view* as it is."""
    own = _pieces_of(view)
    others = {obj.name: one for one in finished_views(scene) if one != view for obj in _pieces_of(one)}
    whole = json.loads(view[MARK])["all"]
    names, alone, asked = _pieces_to_show(scene, [] if whole else own)
    if whole and others:
        # The other garments, and the cloth that goes with them, are not of this one.
        apart = [n for n in names if not others.keys() & set(sewn_garment(scene, [scene.objects[n]]))]
        names = [n for n in names if n in apart or scene.objects[n] in own]
        alone = [n for n in alone if scene.objects[n] in own]
        names = sewn_garment(scene, [scene.objects[n] for n in names]) if names else []
    other = next((others[n] for n in (*names, *alone) if n in others), None)
    if other is not None:
        raise ValueError(iface_("'{first}' and '{second}' are sewn together now. Remove both, and finish the pieces as one").format(
            first=view.name, second=other.name))
    return view, names, alone, asked


def add_finished_view(scene, objects=None, smoothness=None, thickness=None, firm=None, seam_lines=None,
                      lining=None, facing=None, edge=None, plies=None, handmade=None, stitch_dents=None, wear=None, fuzz=None, view=None) -> dict:
    """Show pieces of *scene* as one finished garment: *objects*, sewn or not, and
    those sewn to them. A view that shows some of them is made again with all its
    pieces, and else they get one of their own. Without *objects* every view is made again, or
    *view* alone; the first one shows all sewn pieces and the cloth in the groups with them. Its seams close on the edge of the pieces *firm* instead of halfway;
    without *firm* those of the view there is stay so. The inside gets the
    material *lining*, "" for none, but not where the vertex group *facing* is.
    The cut edges get the material *edge*, "" for none. *plies* are how many layers of cloth
    pieces are made of, ``{object: number}``; those not in it are of one.
    *smoothness*, *thickness*, *seam_lines*, *handmade*, *stitch_dents*, *wear*, *fuzz*, *lining*, *facing* and *edge* change the look of that view; the first starts with the look the last one had.
    Run again, it replaces the view, for seams made since. The pieces
    stay as they are and are left out of the render. ``not_shown`` in the answer
    names the cloth that no seam joins and that the view leaves out, each with the
    reason. Raises ValueError with a readable reason, and leaves the view there was."""
    return drain(add_finished_view_steps(
        scene, objects, smoothness=smoothness, thickness=thickness, firm=firm, seam_lines=seam_lines, lining=lining, facing=facing,
        edge=edge, plies=plies, handmade=handmade, stitch_dents=stitch_dents, wear=wear, fuzz=fuzz, view=view))


def add_finished_view_steps(scene, objects=None, smoothness=None, thickness=None, firm=None, seam_lines=None,
                            lining=None, facing=None, edge=None, plies=None, handmade=None, stitch_dents=None, wear=None, fuzz=None,
                            view=None, job=None):
    """Steps of :func:`add_finished_view`. A view is built beside the one it replaces, in no
    scene, and put there in one step at its end: a run given up before that leaves all as
    it was. *job*: the run they are of (``core.stepped``)."""
    seam_ops._require_writable(scene)
    look = {name: value for name, value in (
        ("smoothness", smoothness), ("thickness", thickness), ("seam_lines", seam_lines), ("handmade", handmade), ("stitch_dents", stitch_dents), ("wear", wear),
        ("fuzz", fuzz), ("lining", lining),
        ("facing", facing), ("edge", edge)) if value is not None}
    for one in finished_views(scene):
        # Its pieces were deleted, and :func:`_remove_empty_view` has not run yet.
        if one != view and not any(obj.users_scene for obj in _pieces_of(one)):
            _remove_view(one)
    if view is not None:
        return (yield from _make_steps(scene, *_again(scene, view), look, firm, plies, job))
    views, whose = finished_views(scene), _whose(scene, objects or [])
    if whose[3] or not views:
        return (yield from _make_steps(scene, *whose, look, firm, plies, job))
    if len(views) == 1:
        return (yield from _make_steps(scene, *_again(scene, views[0]), look, firm, plies, job))
    # Every view is made again, and what is told of pieces goes to the views they are in.
    shown = {one: _pieces_of(one) for one in views}
    for obj in (*(firm or ()), *(plies or ())):
        if not any(obj in own for own in shown.values()):
            raise ValueError(iface_("'{name}' is in no finished view").format(name=obj.name))
    done = []
    for whose in [_again(scene, one) for one in views]:         # all are looked at before one is made
        own = shown[whose[0]]
        held = firm if not firm or any(obj in own for obj in firm) else None
        layers = ({obj: n for obj, n in plies.items() if obj in own} or None) if plies else plies
        done.append((yield from _make_steps(scene, *whose, look, held, layers, job)))
    return {"views": done, "pieces": [name for one in done for name in one["pieces"]], "not_shown": done[-1]["not_shown"],
            "seams_joined": sum(one["seams_joined"] for one in done), "layers_kept": sum(one["layers_kept"] for one in done)}


def follow_meshes_steps(scene, objects, job=None):
    """Steps that make the views that show any of *objects* again, whose meshes were
    replaced: a view holds the numbers of their points. Each keeps its look and
    stays hidden where it was. Returns why one could not be made, for each. Until a view is
    made it rests, as it would show its pieces unsewn; given up, it is there as it was, and
    ``view_problem`` tells that it is to be made again. *job*: the run they are of."""
    from . import fasten_ops

    problems = []
    waiting = {one.name: (one.hide_viewport, one.hide_get(), one.hide_render)
               for one in finished_views(scene) if set(_pieces_of(one)) & set(objects)}
    if not waiting:
        return problems

    def rest(name, hidden):
        if name in scene.objects:
            scene.objects[name].hide_viewport = hidden

    for name in waiting:
        rest(name, True)
    fasten_ops.follow_view(scene, rest=True)
    draw_pieces(scene)
    try:
        yield
        for name, (hidden, unseen, unrendered) in list(waiting.items()):
            if name not in scene.objects:
                continue
            try:
                made = yield from _make_steps(scene, *_again(scene, scene.objects[name]), {}, None, None, job)
            except ValueError as exc:
                problems.append(iface_("'{name}' was not made again: {why}").format(name=name, why=exc))
                continue
            view = scene.objects[made["object"]]
            view.hide_viewport, view.hide_render = hidden, unrendered
            view.hide_set(unseen)
            draw_pieces(scene)
            del waiting[name]
    finally:
        if waiting and not (job is not None and job.stale):
            for name, (hidden, _unseen, _unrendered) in waiting.items():
                rest(name, hidden)
            fasten_ops.follow_view(scene)
            draw_pieces(scene)
    return problems


def _make_steps(scene, old, names, alone, asked, look, firm, plies, job=None):
    """Steps that make the view that shows the sewn pieces *names* and those *alone*, in
    place of *old*, whose look it takes on but for *look*."""
    begun = []
    try:
        return (yield from _view_steps(scene, old, names, alone, asked, look, firm, plies, job, begun))
    except ReferenceError:
        raise ValueError(iface_("A piece was deleted since the finished view was made")) from None
    finally:
        # Of a view given up. An undo or another file took it along, and there is nothing to touch.
        if begun and not (job is not None and job.stale):
            for block in reversed(begun):
                (bpy.data.meshes if isinstance(block, bpy.types.Mesh) else bpy.data.objects).remove(block)
            _remove_unused()


def _view_steps(scene, old, names, alone, asked, look, firm, plies, job, begun):
    """The steps of :func:`_make_steps`. *begun* is empty again once the view is in place;
    until then it holds the mesh and the object of the one being built."""
    def reached(share):
        if job is not None:             # a run that has done other work before does not go back
            job.progress = max(job.progress, share)

    from . import dent_ops, fuzz_ops, stitch_ops, wear_ops

    others = {obj for view in finished_views(scene) if view != old for obj in _pieces_of(view)}
    firm = (firm_pieces(scene, old) if old is not None else []) if firm is None else [obj.name for obj in firm]
    if not names and not alone:
        raise ValueError(iface_("Sew the pieces first: there is no seam to finish"))
    kept_out = {}                       # what cannot be shown, and nobody named
    for name in [n for n in alone if n not in asked]:
        try:
            _refuse_linked([scene.objects[name]])
        except ValueError as exc:
            kept_out[name] = str(exc)
            alone.remove(name)
    mark = _seams_mark(scene, set(names))
    yield
    seams = yield from _joined_seams_steps(scene, set(names), alone)
    pieces = list(seams["objects"].values())
    _refuse_linked(pieces)
    strange = next((obj.name for obj in plies or () if obj not in pieces), None)
    if strange:
        raise ValueError(iface_("'{name}' is no piece of the finished view, so it has no plies there").format(name=strange))
    for piece in pieces:
        with lent():                # it refuses to write under a run, this one too
            drawn = stitch_ops.follow_lines(scene, [piece])
        if drawn and job is not None:
            job.wrote = True
        yield
    # Where the interface turns between the steps it has drawn the old view already.
    lost = _pieces_of_other_points(pieces, old if job is None or bpy.app.background else None)
    for piece in pieces:
        if piece.name in lost:
            if piece.name in asked or piece.name not in alone:
                raise ValueError(lost[piece.name])
            kept_out[piece.name] = lost[piece.name]
    if any(name in alone for name in kept_out):
        alone = [name for name in alone if name not in kept_out]
        seams = yield from _joined_seams_steps(scene, set(names), alone)
        pieces = list(seams["objects"].values())
    reached(0.2)
    yield
    state = get_addon_data(scene).state
    if old is not None:
        look = {**_look_of(old), **look}
    elif not others:
        look = {**{name: getattr(state, "finished_" + name) for name in LOOK}, **look}
    whole = not asked or old is not None and json.loads(old[MARK])["all"]
    called = old.name if old is not None else NAME
    groups = _Groups()
    yield from groups.look_at(old)

    counts = {n: len(o.data.vertices) for n, o in seams["objects"].items()}
    points = finished.seam_points(counts, seams["pairs"])
    corners = []
    for n in counts:
        yield
        corners.append(finished.cut_corners(seams["flats"][n], seams["borders"][n]))
    yield
    sewn = [points[n][0] > 0 for n in counts]
    # The cut turns where a seam ends, at a hem or the tip of a dart. The seam does not.
    ends = finished.seam_ends({n: points[n][0] for n in counts}, seams["runs"])
    # A flap caught in a seam is a layer on it, and has its own side out.
    caught = finished.caught_layers({n: points[n][0] for n in counts}, seams["folded_back"],
                                    [(a[0], b[0]) for a, b in seams["runs"]])
    seams["turned"] ^= caught
    numbers = finished.seam_numbers({n: points[n][0] for n in counts}, [
        () if (a[0] in caught) != (b[0] in caught) else (a, b) for a, b in seams["runs"]])
    yield
    near = yield from _nearness_steps(
        seams["objects"], seams["flats"], seams["borders"], seams["runs"], {n: points[n][0] for n in counts},
        {n: _folded_over(o) for n, o in seams["objects"].items()})
    yield
    faces = [_face_corners(o) for o in seams["objects"].values()]
    yield
    around = yield from in_thread(lambda: finished.cloth_around(
        [seams["flats"][n] for n in counts], faces, [points[n][0] for n in counts]), sum(counts.values()))
    reached(0.4)
    # A firm piece outweighs every side that is not.
    shares = [np.full(counts[n], 1.0 / finished.LEAST_SHARE) if n in firm else seams["shares"][n] for n in counts]
    rows = ([points[n][0] for n in counts], [points[n][1] for n in counts],
            [c * ~s for c, s in zip(corners, sewn)], shares, [c * (s & ~ends[n]) for n, c, s in zip(counts, corners, sewn)], [numbers[n] for n in counts],
            *zip(*(near[n] for n in counts)), *([np.full(k, x, dtype=np.float32) for k in counts.values()]
                                                 for x in (0.0, finished.FAR, 0.0, 1.0, 1.0, 1.0)), around,
            [np.zeros(k, dtype=np.float32) for k in counts.values()],
            *([np.full(k, x, dtype=np.float32) for k in counts.values()] for x in (-finished.FAR, 1.0, -finished.FAR, 1.0, 1.0)))
    mesh = bpy.data.meshes.new(NAME)
    begun.append(mesh)
    mesh.vertices.add(sum(counts.values()))
    for (name, kind), parts in zip(_TABLE + _TOLD, rows, strict=True):
        mesh.attributes.new(name, kind, "POINT").data.foreach_set("value", np.concatenate(parts))
    tied = bool(seams["tied"])
    if tied:
        for (name, kind), values in zip(_TIED, finished.tie_table(counts, seams["tied"], points)):
            mesh.attributes.new(name, kind, "POINT").data.foreach_set("value", values)
    # In no scene until it is whole, so it is neither drawn nor saved nor found.
    view = bpy.data.objects.new(called, mesh)
    begun.append(view)
    view[MARK] = json.dumps({
        "pieces": [[len(o.data.vertices), len(o.data.polygons)] for o in pieces],
        "seams": mark,
        "firm": [k for k, o in enumerate(pieces) if o.name in firm],
        "all": whole, "look": True})
    _write_look(view.ppf_finished, {**look, "lining": look.get("lining") or None, "edge": look.get("edge") or None})
    view.hide_select = True      # a click reaches the pieces below it
    yield
    reach = reach_of(scene, pieces)
    # Cloth that no seam joins looks out; the garment may look in.
    garment = [piece for piece in pieces if piece.name not in alone]
    out = _faces_out(garment, seams["turned"]) if garment else True
    if not out:
        seams["turned"] |= set(alone)
    view[MARK] = json.dumps({**json.loads(view[MARK]), "inward": [k for k, o in enumerate(pieces) if (o.name in seams["turned"]) == out]})
    yield
    kind = "NODES" if loop_surface.suits(pieces) else "SUBSURF"
    maps = dent_ops.maps_of(scene, pieces, _joined_uv(pieces))
    joined_uv, hold = _joined_uv(pieces), _HOLD[kind]
    yield from groups.give(view, "Sew", _sew_key(pieces, seams["turned"], caught, reach, len(seams["runs"]), hold, tuple(maps), tied),
                           lambda: _sew_nodes_steps(pieces, seams["turned"], reach, len(seams["runs"]), hold, maps, tied, caught))
    reached(0.7)
    if kind == "NODES":
        yield from groups.give(view, "Smooth", joined_uv, lambda: loop_surface.surface_steps(_Nodes("Finished View Smooth"), joined_uv))
    else:
        smooth = view.modifiers.new("Smooth", kind)
        smooth.boundary_smooth = "PRESERVE_CORNERS"
        # The points of the divided mesh instead of the surface it tends to: seven
        # times faster on a jacket, and closer to the solved points.
        smooth.use_limit_surface = False
    yield from groups.give(view, "Even Seams", joined_uv, lambda: _seam_nodes_steps(joined_uv))
    uv = _render_uv(sorted(pieces, key=lambda o: bool(_render_uv(o)))[-1])
    yield from groups.give(view, "Turned Sides", uv, lambda: _turned_sides_nodes_steps(uv))
    view.modifiers.new("Thickness", "SOLIDIFY").offset = 0.0
    yield from groups.give(view, "Cloth Sides", None, _sides_nodes)
    yield from groups.give(view, "Lining", out, lambda: _lining_nodes(float(out)))
    yield from groups.give(view, "Turned Rim", (uv, out), lambda: _turned_rim_nodes_steps(uv, 1.0 if out else -1.0))
    # On the finished surface: Thickness would close a groove made before it.
    yield from groups.give(view, "Seam Sides", reach, lambda: _mark_nodes(_WIDE * reach))
    if not _bevel_node():
        sides = view.modifiers.new("Seam Lines", "BEVEL")
        sides.width, sides.segments, sides.limit_method, sides.use_clamp_overlap = _WIDE * reach, 4, "WEIGHT", False
    yield from groups.give(view, "Seam Groove", reach, lambda: _groove_nodes(_WIDE * reach))
    yield from groups.give(view, "Turned Edge", None, _edge_nodes)
    yield from groups.give(view, "Facing Edge", None, _border_nodes)
    yield from groups.give(view, "Turned Shade", None, _turned_shade_nodes)
    painted = tuple(sorted(set(maps)))
    yield from groups.give(view, dent_ops.NAME, painted, lambda: dent_ops.place_nodes(painted))
    dented = view.modifiers[dent_ops.NAME]
    dented.show_viewport = dented.show_render = False       # ``dent_ops.paint`` shows it
    yield from groups.give(view, wear_ops.NAME, None, wear_ops.wear_nodes)
    reached(0.9)
    # What the look reads of the pieces, which ``update_look`` below then finds kept.
    wear_ops.put_back(view, wear_ops.kept(old))
    shown = view.ppf_finished
    if shown.wear > 0.0:
        wear_ops.renew(scene, view)
        yield
    _read_facing(scene, view, shown.facing if shown.thickness > 0.0 and shown.lining is not None else "")
    yield
    _read_turned(scene, view)
    yield
    _read_strips(scene, view)
    yield
    # Nothing shows it yet, so all that is left to write then are the names.
    _apply_look(scene, view)
    yield
    yield from groups.look_back()
    not_shown = [{"name": o.name, "why": kept_out.get(o.name) or (
        iface_("No seam joins it to the pieces shown") if near or asked
        else iface_("No seam joins it, and no piece of its group is sewn"))}
        for o, near in _unsewn(scene) if o.name not in seams["objects"] and o not in others]
    # Blender evaluates the new view right after the step below, so it gets a turn of its own.
    yield WAIT

    # From here on in one step: the old view goes and the new one takes its place.
    for piece, (count, faces) in zip(pieces, json.loads(view[MARK])["pieces"]):
        if scene.objects.get(piece.name) is not piece:
            raise ReferenceError
        if (len(piece.data.vertices), len(piece.data.polygons)) != (count, faces):
            raise ValueError(iface_("The mesh of '{name}' changed since the finished view was made").format(name=piece.name))
    if job is not None:
        job.wrote = True
    _show_again(scene, others)
    _show_only_in(pieces)
    _remove_view(old)
    begun.clear()
    groups.take_over()
    view.name, mesh.name = called, NAME
    scene.collection.objects.link(view)
    for piece in pieces if plies is not None else ():
        if piece.ppf_tailor.plies != plies.get(piece, 1.0):
            piece.ppf_tailor.plies = plies.get(piece, 1.0)
    # Before the look: its fibers have the view evaluated, and a piece written after that has it done again.
    draw_pieces(scene)
    update_look(scene, view)
    invalidate_overlays()        # the stitches of the pieces are no longer drawn
    _tint_groups()
    dent_ops.paint()
    groups.close()
    held = _look_of(view)
    return {"object": view.name, "pieces": [o.name for o in pieces], "not_shown": not_shown, "seams_joined": seams["joined"],
            "layers_kept": seams["layers"], "firm": firm_pieces(scene, view),
            **{name: value if name not in ("lining", "edge") else value.name if value else "" for name, value in held.items()},
            "plies": {o.name: round(o.ppf_tailor.plies, 4) for o in pieces if o.ppf_tailor.plies != 1.0},
            **({"wear_missing": wear_ops.missing(view)} if wear_ops.missing(view) else {}),
            **({"fuzz_missing": fuzz_ops.missing(view)} if fuzz_ops.missing(view) else {})}


def described(scene, view) -> dict:
    """What the Tailor panel shows of *view*."""
    from . import fuzz_ops, wear_ops

    pieces = _pieces_of(view)
    look = {name: value if name not in ("lining", "edge") else value.name if value else ""
            for name, value in _look_of(view).items()}
    return {"name": view.name, "pieces": [o.name for o in pieces], "firm": firm_pieces(scene, view), **look,
            "plies": {o.name: round(o.ppf_tailor.plies, 4) for o in pieces if o.ppf_tailor.plies != 1.0},
            "problem": view_problem(scene, view) or None,
            "wear_missing": wear_ops.missing(view) or None,
            "fuzz_missing": fuzz_ops.missing(view) or None}


def _tint_groups() -> None:
    """Show the group colors, or none while there is a view."""
    from ..ui.dynamics.overlay import apply_object_overlays
    apply_object_overlays()


def _remove_view(view) -> None:
    """Remove *view*, if there is one, and what no view uses any more, also of
    one that was deleted by hand."""
    from . import fuzz_ops

    fuzz_ops.remove(view)
    if view is not None:
        mesh = view.data
        bpy.data.objects.remove(view)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    _remove_unused()


def _remove_unused() -> None:
    """Remove what no view uses any more."""
    for kind in (bpy.data.node_groups, bpy.data.materials):       # the groups first: they use the material
        # A group may be all that used another one.
        while unused := [b for b in kind if b.get(MARK) and b.users == 0]:
            for block in unused:
                kind.remove(block)


def remove_finished_view(scene, view=None) -> bool:
    """Take *view*, or every finished view, away and show the pieces as before.
    False when there is none."""
    from . import dent_ops

    if not is_shown(scene):
        return False
    seam_ops._require_writable(scene)
    gone = finished_views(scene) if view is None else [view]
    kept = {obj for one in finished_views(scene) if one not in gone for obj in _pieces_of(one)}
    for one in gone or [None]:
        _remove_view(one)
    _show_again(scene, kept)
    _tell_fastened(scene)
    dent_ops.paint()
    invalidate_overlays()
    _tint_groups()
    return True


@bpy.app.handlers.persistent
def _follow_pieces(scene, depsgraph) -> None:
    """Draw a piece while it is edited or the view is hidden. Show a deleted piece no more, and let the view go with its last one. The
    nodes of the view would keep a piece that is in no scene, and draw it. An
    undo of the deletion loads the view as it was, and a redo comes here again."""
    screen = getattr(bpy.context, "screen", None)
    if screen is not None and screen.is_animation_playing:
        return
    # Edit Mode comes and goes as an update of the object, the eye as one of the scene.
    changed = {type(update.id) for update in depsgraph.updates}
    if changed & {bpy.types.Scene, bpy.types.Object}:
        draw_pieces(scene)
    if bpy.types.Scene not in changed:
        return
    for view in finished_views(scene):
        if "Sew" not in view.modifiers:
            continue
        pieces = [obj for obj, *_counts in _viewed(view)]
        gone = [k for k, obj in enumerate(pieces) if obj is not None and not obj.users_scene]
        if not gone or seam_ops.write_refusal(scene):
            continue
        for k in gone:
            view.modifiers["Sew"].node_group.nodes[f"Piece {k}"].inputs["Object"].default_value = None
        _tell_fastened(scene)
        # Blender ends when an object is removed while it still updates the scene.
        if len(gone) == sum(obj is not None for obj in pieces) and not bpy.app.timers.is_registered(_remove_empty_view):
            bpy.app.timers.register(_remove_empty_view, persistent=True)


def _remove_empty_view() -> None:
    """Remove the view of every scene that has none of its pieces left."""
    for scene in bpy.data.scenes:
        for view in finished_views(scene):
            if "Sew" in view.modifiers and not _pieces_of(view) and not seam_ops.write_refusal(scene):
                remove_finished_view(scene, view)


# [node] finished_view, finished_view.view_name
# [feature] op:object.tailor_finished_view
@refuse_when_unavailable
class OBJECT_OT_TailorFinishedView(SteppedOperator, Operator):
    """Show the pieces as one finished garment, with the seams joined, on every frame. Select pieces to finish only them and what is sewn to them"""

    bl_idname = "object.tailor_finished_view"
    bl_label = "Finished View"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_TailorFinishedView.again
    again: BoolProperty(  # pyright: ignore
        name="Rebuild", default=False, options={"SKIP_SAVE"},
        description="Make the finished view again, from the pieces and seams as they are now",
    )

    @classmethod
    def description(cls, context, properties):
        problem = view_problem(context.scene, shown_view(context)) if properties.again else ""
        if problem:
            return problem
        if properties.again:
            return tip_("Make the finished view again, from the pieces and seams as they are now")
        return tip_(cls.__doc__)

    @classmethod
    def poll(cls, context):
        return seam_ops._poll(cls)

    def steps(self, context, job):
        try:
            if self.again:
                done = yield from add_finished_view_steps(context.scene, view=shown_view(context), job=job)
            else:
                done = yield from add_finished_view_steps(context.scene, selected_objects(context), job=job)
        except ValueError as exc:
            return seam_ops._fail(told(self), exc)
        # [feature] msg:OBJECT_OT_TailorFinishedView.finished_view_joined_seams_of_pieces
        told(self).report({"INFO"}, iface_("Finished view: joined {seams} seams of {pieces} pieces").format(
            seams=done["seams_joined"], pieces=len(done["pieces"])))
        if done["not_shown"]:
            # [feature] msg:OBJECT_OT_TailorFinishedView.not_in_the_finished_view_select
            told(self).report({"WARNING"}, iface_("Not in the finished view: {names}. Select them with the garment to show them").format(
                names=", ".join(row["name"] for row in done["not_shown"])))
        return {"FINISHED"}


# [node] finished_view.firm
# [feature] op:object.tailor_firm_edge
@refuse_when_unavailable
class OBJECT_OT_TailorFirmEdge(SteppedOperator, Operator):
    """Close the seams of the active piece on its edge instead of halfway, as for a waistband. Press again to undo"""

    bl_idname = "object.tailor_firm_edge"
    bl_label = "Firm Edge"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = active_object(context)
        return obj is not None and PIECE in obj and seam_ops._poll(cls)

    def steps(self, context, job):
        scene, piece = context.scene, active_object(context)
        view = finished_view(scene, piece)
        try:
            if view is None:
                raise ValueError(view_problem(scene))
            firm = set(firm_pieces(scene, view)) ^ {piece.name}
            yield from add_finished_view_steps(scene, firm=[scene.objects[n] for n in firm], view=view, job=job)
        except ValueError as exc:
            return seam_ops._fail(told(self), exc)
        return {"FINISHED"}


# [node] finished_view
# [feature] op:object.tailor_remove_finished_view
@refuse_when_unavailable
class OBJECT_OT_TailorRemoveFinishedView(Operator):
    """Turn the finished view off and show the pieces as they were"""

    bl_idname = "object.tailor_remove_finished_view"
    bl_label = "Remove Finished View"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return is_shown(context.scene) and seam_ops._poll(cls)

    def execute(self, context):
        try:
            remove_finished_view(context.scene, shown_view(context))
        except ValueError as exc:
            return seam_ops._fail(self, exc)
        return {"FINISHED"}


# [node] none: selects objects in the viewport
# [feature] op:object.tailor_pick_garment
@refuse_when_unavailable
class OBJECT_OT_TailorPickGarment(Operator):
    """Select the pieces of this finished view, to set its look"""

    bl_idname = "object.tailor_pick_garment"
    bl_label = "Pick Garment"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_TailorPickGarment.view
    view: StringProperty(  # pyright: ignore
        name="View", default="", options={"SKIP_SAVE", "HIDDEN"}, description="Name of the finished view")

    @classmethod
    def poll(cls, context):
        return mode(context) == "OBJECT" and bool(finished_views(context.scene))

    def execute(self, context):
        view, layer = context.scene.objects.get(self.view), context.view_layer
        pieces = [obj for obj in _pieces_of(view) if obj.visible_get(view_layer=layer)] if view in finished_views(context.scene) else []
        if not pieces:
            return {"CANCELLED"}
        for obj in selected_objects(context):
            obj.select_set(False)
        for obj in pieces:
            obj.select_set(True)
        layer.objects.active = pieces[0]
        return {"FINISHED"}


classes = (OBJECT_OT_TailorFinishedView, OBJECT_OT_TailorFirmEdge, OBJECT_OT_TailorRemoveFinishedView, OBJECT_OT_TailorPickGarment)


def register():
    tailor_piece.register()
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.app.handlers.depsgraph_update_post.append(_follow_pieces)


def unregister():
    from ..ui.dynamics.utils import unregister_classes

    if bpy.app.timers.is_registered(_remove_empty_view):
        bpy.app.timers.unregister(_remove_empty_view)
    for handler in [h for h in bpy.app.handlers.depsgraph_update_post if h.__name__ == _follow_pieces.__name__]:
        bpy.app.handlers.depsgraph_update_post.remove(handler)
    unregister_classes(classes)
    tailor_piece.unregister()
