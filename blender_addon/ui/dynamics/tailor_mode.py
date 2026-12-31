# File: tailor_mode.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Tailor mode: one modal operator in the 3D viewport. The artist clicks a run
# of edges on one piece (side A), a run on another (side B) and sees the tie
# lines the seam will make before pressing Enter to sew.
#
# All state lives in ``TailorSession`` (plain Python, no events), so the mode
# can be driven and tested without a window: ``click_run`` is a click on an
# edge, ``sew`` is Enter. The operator only turns events into those calls.
#
# A click picks what is seen: the pattern edge (the border, a dart or a marked
# line) within PICK_PIXELS of the pointer that no nearer object covers. With
# Alt it picks the mesh line under the pointer instead.
#
# Undo is Blender's own. The picks are written to the scene (``tailor_picks``)
# and every action pushes one step, so after an undo or a redo the session
# reads them back with the seams.
#
# A click on a sewn seam selects it (``editing``): its runs, notches and
# settings are loaded as if just picked, and each change is written to the seam
# at once. The buttons are those that have something to do now (``tools``).
#
# The scene changes under the mode (the panel, MCP, undo, a script), so the
# session names it by ``session_uid`` and ``sync`` brings the pieces, the
# committed seams and the suggestions in line with it: on every timer tick and
# before every action.
#
# The first read, Find and the sewing of found seams run in slices (``_work``), and the
# mode lets every event through to them meanwhile.
#
# Cost: per object the world pose, edge kinds and a BVH are built once when
# the mode starts and again only when the vertex count or the object matrix
# changes. Committed seams are one line batch each, rebuilt when the stored
# seams string or a piece changes. The mouse-move work is one projection of
# the pattern edges, a few ray casts and, when the edge changes, one run walk.

import json
import time

import numpy as np

import bpy  # pyright: ignore
import blf  # pyright: ignore
import gpu  # pyright: ignore

from bpy.props import BoolProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore
from bpy_extras import view3d_utils  # pyright: ignore
from gpu_extras.batch import batch_for_shader  # pyright: ignore
from mathutils import Vector  # pyright: ignore

from ...core import seam as seam_math
from ...core import seam_fold, seam_pick, selection
from ...core.numpy_mesh_utils import edge_vertex_indices, loop_edge_indices, loop_vertex_indices
from ...core.pattern import PatternError
from ...core.stepped import Job, drain, running_label, sliced
from ...core.utils import attach_modal
from ...core.uuid_registry import object_index, object_named
from ...i18n.text import iface_, join, tip_
from ...models.groups import get_addon_data, has_addon_data, member_index
from ..icons import icon_texture

# The palette of the Tailor panel: A orange #F28C28, B blue #2BA8E0.
COLOR_A = (0.949, 0.549, 0.157, 1.0)
COLOR_B = (0.169, 0.659, 0.878, 1.0)
COLOR_HOVER = (1.0, 1.0, 0.85, 0.55)
COLOR_NOTCH = (1.0, 0.95, 0.2, 1.0)
# The arc that shows which way a welded seam folds; the stitch overlay's too.
COLOR_FOLD = (0.35, 1.0, 0.75, 1.0)
COLOR_TIE = (0.95, 0.95, 0.95, 0.75)
# Muted colors of the committed seams, one per seam in turn.
PALETTE = (
    (0.55, 0.75, 0.55, 0.55),
    (0.75, 0.60, 0.80, 0.55),
    (0.80, 0.75, 0.50, 0.55),
    (0.55, 0.70, 0.85, 0.55),
    (0.85, 0.60, 0.55, 0.55),
    (0.60, 0.80, 0.80, 0.55),
)
EASE_OK = 5.0
EASE_WARN = 10.0
EASE_RANGE = 20.0
TIE_GREEN = (0.35, 0.85, 0.40, 0.9)
TIE_AMBER = (1.0, 0.80, 0.20, 0.9)
TIE_RED = (1.0, 0.30, 0.25, 0.9)
# A fold is dragged in steps of this many degrees; with Shift, of one.
FOLD_STEP = 5
# The arc of a selected seam is at least this long a radius, in pixels.
FOLD_PIXELS = 44.0
EASE_COLORS = {"matched": TIE_GREEN, "ease": TIE_GREEN, "heavy": TIE_AMBER, "mismatch": TIE_RED,
               "pleated": TIE_GREEN}
EASE_ICONS = {"matched": "ease_matched", "ease": "ease_ok", "heavy": "ease_heavy", "mismatch": "ease_mismatch",
              "pleated": "pleat"}
# How far from the pointer a run, a seam or a handle is still meant.
PICK_PIXELS = 15.0
# An object hides what lies more than this many pixels' width behind it.
_COVER_PIXELS = 2.0
# How many of the nearest edges are tried for one that is not covered.
_PICK_TRIES = 48
# A suggested seam is drawn with at most this many dashed ties.
_GHOST_TIES = 12
COLOR_GHOST = (0.55, 0.88, 1.0, 1.0)
COLOR_GHOST_HOT = (1.0, 0.95, 0.4, 1.0)
COLOR_GHOST_OFF = (0.8, 0.8, 0.8, 0.28)
_MAX_VERTS = 2_000_000


# --------------------------------------------------------------------------
# Per-object cache
# --------------------------------------------------------------------------


class _Piece:
    """World pose, edge kinds and BVH of one shell mesh."""

    def __init__(self, scene, obj):
        drain(self._read_steps(scene, obj))

    @classmethod
    def steps(cls, scene, obj):
        """Steps that give the piece of *obj*."""
        piece = cls.__new__(cls)
        yield from piece._read_steps(scene, obj)
        return piece

    def _read_steps(self, scene, obj):
        from mathutils.bvhtree import BVHTree  # pyright: ignore

        from ...mesh_ops import seam_ops

        self.name = obj.name
        mesh = obj.data
        self.stamp = self.stamp_of(scene, obj)
        pos, cut = seam_ops._piece_arrays(scene, obj)
        n_v, n_e = len(mesh.vertices), len(mesh.edges)
        yield
        self.edges = edge_vertex_indices(mesh)
        loops_v, loops_e = loop_vertex_indices(mesh), loop_edge_indices(mesh)
        start = np.zeros(len(mesh.polygons), dtype=np.int32)
        total = np.zeros(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_start", start)
        mesh.polygons.foreach_get("loop_total", total)
        seam_flag = np.zeros(n_e, dtype=bool)
        sharp_flag = np.zeros(n_e, dtype=bool)
        mesh.edges.foreach_get("use_seam", seam_flag)
        mesh.edges.foreach_get("use_edge_sharp", sharp_flag)
        # The placed piece, and the cloth its runs are measured on.
        self.pos, self.cut = pos, cut
        self.center = pos.mean(axis=0)
        self.kinds = seam_pick.edge_kinds(
            np.bincount(loops_e, minlength=n_e), seam_flag, sharp_flag
        )
        self.outline = np.flatnonzero(self.kinds != seam_pick.INTERIOR)
        # Loop k of a face is the edge from its k-th vertex to the next.
        self._loop_start, self._loop_edges = start, loops_e
        yield
        if len(total) and (total == total[0]).all():
            self.polys = loops_v.reshape(-1, int(total[0])).tolist()
        else:
            corners = loops_v.tolist()
            self.polys = [corners[s:e] for s, e in zip(start.tolist(), (start + total).tolist())]
        yield
        places = pos.tolist()
        yield
        self.bvh = BVHTree.FromPolygons(places, self.polys, all_triangles=False)
        self._edges_at_vertex = {}
        assert n_v == len(pos)

    @staticmethod
    def stamp_of(scene, obj):
        from ...mesh_ops import seam_ops

        mesh = obj.data
        return (
            len(mesh.vertices), len(mesh.edges), len(mesh.polygons),
            tuple(v for row in obj.matrix_world for v in row),
            seam_ops.pattern_settings(scene, obj),
        )

    def edge_at(self, face_index, location):
        """Index of the edge of face *face_index* nearest *location*."""
        verts = self.polys[face_index]
        n = len(verts)
        pairs = [(k, (k + 1) % n) for k in range(n)]
        k = seam_pick.nearest_edge_on_face(location, self.pos[verts], pairs)
        return int(self._loop_edges[self._loop_start[face_index] + k])

    def edge_between(self, i, j):
        """Index of the edge joining vertices *i* and *j*."""
        ends = np.sort(self.edges, axis=1)
        low, high = sorted((int(i), int(j)))
        return int(np.flatnonzero((ends[:, 0] == low) & (ends[:, 1] == high))[0])

    def adjacency(self, kind):
        """The edges of *kind* at each vertex, built at the first walk."""
        found = self._edges_at_vertex.get(kind)
        if found is None:
            found = self._edges_at_vertex[kind] = seam_pick.kind_adjacency(
                self.edges, self.kinds, kind, len(self.pos))
        return found

    def nearest_vertex(self, face_index, location):
        verts = list(self.polys[face_index])
        d = np.linalg.norm(self.pos[verts] - np.asarray(location), axis=1)
        return int(verts[int(np.argmin(d))])


# --------------------------------------------------------------------------
# Session
# --------------------------------------------------------------------------


class _Lines:
    """Line segments or a strip held as numpy, turned into a GPU batch the
    first time they are drawn."""

    def __init__(self, coords, strip=False, colors=None):
        self.coords = np.asarray(coords, dtype=np.float32).reshape(-1, 3)
        self.strip = strip
        self.colors = None if colors is None else np.asarray(colors, dtype=np.float32)
        self._batch = None

    def batch(self, shader):
        if self._batch is None:
            kind = "LINE_STRIP" if self.strip else "LINES"
            attrs = {"pos": self.coords}
            if self.colors is not None:
                attrs["color"] = self.colors
            self._batch = batch_for_shader(shader, kind, attrs)
        return self._batch


def tension_colors(lengths):
    """One RGBA per tie: green near the median length, amber and red as a tie
    gets much shorter or longer, so uneven ease shows on the lines."""
    lengths = np.asarray(lengths, dtype=np.float64)
    med = float(np.median(lengths)) if len(lengths) else 0.0
    if med <= 1e-12:
        return np.tile(TIE_GREEN, (len(lengths), 1))
    t = np.clip((np.abs(lengths / med - 1.0) - 0.1) / 0.4, 0.0, 1.0)[:, None]
    g, a, r = (np.array(c) for c in (TIE_GREEN, TIE_AMBER, TIE_RED))
    return np.where(t < 0.5, g + (a - g) * (t * 2), a + (r - a) * (t * 2 - 1))


def dashes(segments, count=3):
    """Each segment (N, 2, 3) cut into *count* short dashes: (N * count, 2, 3)."""
    segs = np.asarray(segments, dtype=np.float64)
    a, b = segs[:, 0], segs[:, 1]
    out = []
    for k in range(count):
        t0, t1 = (k + 0.1) / count, (k + 0.65) / count
        out.append(np.stack([a + (b - a) * t0, a + (b - a) * t1], axis=1))
    return np.concatenate(out, axis=0)


class _View:
    """A 3D view as the pointer meets it: where points are on the screen, and
    whether something nearer covers them."""

    def __init__(self, region, rv3d):
        self.region, self.rv3d = region, rv3d
        self.matrix = np.array(rv3d.perspective_matrix, dtype=np.float64)
        self.reach = PICK_PIXELS * _scale()

    def project(self, points):
        """``(xy, w)``: pixels and clip-space w; a point behind the view has
        w <= 0 and no place on the screen."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        clip = np.hstack([pts, np.ones((len(pts), 1))]) @ self.matrix.T
        w = clip[:, 3]
        front = w > 1e-6
        ndc = np.where(front[:, None], clip[:, :2] / np.where(front, w, 1.0)[:, None], 1e9)
        return (ndc * 0.5 + 0.5) * (self.region.width, self.region.height), w

    def ray(self, xy):
        origin = view3d_utils.region_2d_to_origin_3d(self.region, self.rv3d, xy)
        direction = view3d_utils.region_2d_to_vector_3d(self.region, self.rv3d, xy)
        return origin, direction.normalized()

    def _away(self, segs, mouse):
        """``(pixels, place along it, w of its ends)`` of each of *segs* (N, 2, 3)."""
        xy, w = self.project(segs)
        xy, w = xy.reshape(-1, 2, 2), w.reshape(-1, 2)
        dist, s = seam_pick.screen_distances(xy[:, 0], xy[:, 1], mouse)
        dist[(w <= 1e-6).any(axis=1)] = np.inf
        return dist, s, w

    def in_reach(self, items, mouse):
        """The numbers of the *items* that have one of their ``segments`` within
        reach of *mouse*. Asked for all at once: a view shows hundreds of seams, and
        the pointer is over one or two of them."""
        if not items:
            return []
        dist = self._away(np.concatenate([item["segments"] for item in items]), mouse)[0]
        owner = np.repeat(np.arange(len(items)), [len(item["segments"]) for item in items])
        # A pixel more than ``near`` takes, which decides.
        return np.unique(owner[dist <= self.reach + 1.0]).tolist()

    def near(self, segments, mouse):
        """``(index, pixels, point)`` of the *segments* (N, 2, 3) within reach
        of *mouse*, nearest first; *point* is the place nearest to it."""
        segs = np.asarray(segments, dtype=np.float64).reshape(-1, 2, 3)
        if not len(segs):
            return
        dist, s, w = self._away(segs, mouse)
        for k in np.argsort(dist, kind="stable")[:_PICK_TRIES]:
            if dist[k] > self.reach:
                return
            u = seam_pick.depth_correct(s[k], *w[k])
            yield int(k), float(dist[k]), segs[k, 0] + u * (segs[k, 1] - segs[k, 0])

    def pixel(self, point):
        """How wide one pixel is at *point*, in world units."""
        w = self.project(point)[1][0]
        return 2.0 * w / (self.region.width * np.linalg.norm(self.matrix[0, :3]))

    def distance(self, segments, mouse):
        """Pixels from *mouse* to the nearest of *segments*; inf out of reach."""
        return next((dist for _k, dist, _p in self.near(segments, mouse)), np.inf)

    def covered(self, point, cast):
        """Whether *cast* ``(origin, direction) -> distance or None`` meets
        something in front of *point*."""
        xy, _w = self.project(point)
        origin, direction = self.ray(xy[0])
        hit = cast(origin, direction)
        if hit is None:
            return False
        return hit < (Vector(point) - origin).dot(direction) - _COVER_PIXELS * self.pixel(point)


class _Side:
    """One picked run."""

    def __init__(self, name, verts, closed, kind):
        self.name = name
        self.verts = [int(v) for v in verts]
        self.closed = bool(closed)
        self.kind = kind
        self.lines = None
        self.length = None

    def chain(self):
        """The vertices as a seam chain (a closed run repeats its start)."""
        return self.verts + [self.verts[0]] if self.closed else list(self.verts)

    def overlaps(self, other):
        """Whether the two runs are on one piece and share an edge."""
        if other is None or self.name != other.name:
            return False
        mine, theirs = self.chain(), other.chain()
        edges = {frozenset(e) for e in zip(mine, mine[1:])}
        return any(frozenset(e) in edges for e in zip(theirs, theirs[1:]))


def _seam_key(pair, seam):
    return (pair.object_a_uuid, pair.object_b_uuid, tuple(seam["a"]), tuple(seam["b"]))


class TailorSession:
    def __init__(self, scene, load=True):
        """Without *load* it has no pieces before :meth:`first_read_steps` ran."""
        self.scene_uid = scene.session_uid
        self.working = False    # a sliced run of the mode goes on (``_work``)
        self.find_later = False  # :meth:`sync` leaves its search to the caller
        self.to_find = None     # ``(what the picks held of the search,)`` left so
        self.stale = False  # an undo or redo replaced the scene's data
        self.pieces: dict[str, _Piece] = {}
        self._outlined = None  # the pieces and what ``_outlines`` made of them
        self.side_a = None
        self.side_b = None
        self.hover = None  # (object name, edge, _Side)
        self.hover_notch = None  # (object name, vertex) a click would notch
        self.editing = None  # the _seam_key of the selected seam
        self.loaded = None  # the selected seam whose runs are shown
        self.panel_seam = None  # the _seam_key the panel edits, as last seen
        self.fold_drag = None  # (key, degrees or None before it moved)
        self.hover_seam = None  # index into committed
        self.hover_fold = None  # index into committed, over the arc of its fold
        self.notches: list = []
        self.pending = {"A": None, "B": None}  # chain position of a half notch
        self.notch_mode = False
        self.stride = 1
        self.reverse = None  # None: decided by the ends
        self.preview = None
        self.preview_lines = None
        self.committed: list = []
        self._committed_keys: dict = {}
        self.ease_mode = "uniform"  # where the next sewn seam gathers its ease
        self.ease_power = 2.0
        self.pleated = False  # whether the next seam ties run A where it lies
        self.suggestions: list = []  # Find Seams ghosts, best first
        self.hover_suggestion = None  # index into suggestions
        self.mouse = None  # region pixels of the cursor
        self.message = ""
        self.message_is_error = False
        self.message_icon = None
        # Pairs (their uuids) that Fold welded: they come apart when it is off.
        self.fold_welded = set()
        self.message_time = 0.0
        # Marks the picks written by this run of the mode: an undo into an
        # earlier run finds none.
        self.run = f"{time.time():.6f}"
        self.blockers: list = []  # names of the objects that cover the pieces
        if load:
            self.load()

    # -- pieces ------------------------------------------------------------

    @property
    def scene(self):
        """The scene the mode was started on. Looked up each time: an undo
        frees the one held before and reads it again."""
        for scene in bpy.data.scenes:
            if scene.session_uid == self.scene_uid:
                return scene
        raise ReferenceError("the scene of Tailor mode is gone")

    def load(self):
        drain(self.first_read_steps())

    def first_read_steps(self, job=None):
        """Steps of the first read: a large piece takes long, and many do."""
        self.pieces.clear()
        names = self._wanted()

        def read():
            for k, name in enumerate(names):
                if job is not None:
                    job.progress = k / len(names)
                yield from self._refresh_steps(name)
                yield

            yield from self._sync_steps()

        yield from sliced(read(), member_index)

    @object_index()
    def _wanted(self) -> dict:
        """The names of the shell meshes that are visible now, in order."""
        from ...mesh_ops import seam_ops

        scene = self.scene
        # One walk of the scene: a lookup by name walks its objects.
        shown = {}
        for obj in scene.objects:
            shown.setdefault(obj.name, obj)
        # In order, each once.
        return dict.fromkeys(
            obj.name for obj in seam_ops._shell_pieces(scene)
            if shown.get(obj.name) == obj and obj.visible_get()
            and len(obj.data.vertices) <= _MAX_VERTS)

    @object_index()
    def reconcile_pieces(self):
        """Make the pieces the shell meshes that are visible now, each as it
        stands now. True when one was added, dropped or rebuilt."""
        wanted = self._wanted()
        changed = False
        for name in [n for n in self.pieces if n not in wanted]:
            del self.pieces[name]
            self.drop_picks_on(name)
            changed = True
        for name in wanted:
            before = self.pieces.get(name)
            changed |= self.refresh_piece(name) is not before
        return changed

    def object(self, name):
        obj = object_named(name)
        if obj is None or obj.type != "MESH":
            return None
        return obj

    def refresh_piece(self, name):
        """The piece for *name*, rebuilt when the mesh or matrix changed;
        None when the object is gone (and the picks on it are dropped)."""
        return drain(self._refresh_steps(name))

    def _refresh_steps(self, name):
        """Steps of :meth:`refresh_piece`."""
        obj = self.object(name)
        piece = self.pieces.get(name)
        if obj is None:
            self.pieces.pop(name, None)
            self.drop_picks_on(name)
            return None
        if piece is None or piece.stamp != _Piece.stamp_of(self.scene, obj):
            try:
                piece = yield from _Piece.steps(self.scene, obj)
            except Exception as exc:
                if isinstance(exc, PatternError):
                    self.say(str(exc), error=True)
                self.pieces.pop(name, None)
                self.drop_picks_on(name)
                return None
            changed = name in self.pieces
            self.pieces[name] = piece
            if changed:
                self.drop_picks_on(name)
        return piece

    def drop_picks_on(self, name):
        for key in ("side_a", "side_b"):
            side = getattr(self, key)
            if side is not None and side.name == name:
                setattr(self, key, None)
                self._drop_notches()
        self.hover = None
        self.update_preview()

    # -- the picks as one undo step ----------------------------------------

    def picks(self):
        """What is picked, found or selected, as plain values. The runs of a
        selected seam are the seam's own."""
        def run(side):
            return None if side is None or self.editing else [side.name, side.verts, side.closed, side.kind]

        return {
            "run": self.run, "a": run(self.side_a), "b": run(self.side_b),
            "notches": [list(n) for n in self.notches], "pending": self.pending,
            "notch_mode": self.notch_mode, "reverse": self.reverse, "stride": self.stride,
            "ease": self.ease_mode, "power": self.ease_power, "pleated": self.pleated,
            "find": [self._ghost(g) for g in self.suggestions if not g["keep"]] if self.suggestions else None,
            "editing": self.editing,
            # Undone with the fold that turned the pair's Weld on, or a Weld
            # turned on by hand later would be turned off by laying it flat.
            "fold_welded": sorted(list(uuids) for uuids in self.fold_welded),
        }

    def store_picks(self):
        """Write the picks to the scene. True when they changed there."""
        state = get_addon_data(self.scene).state
        text = json.dumps(self.picks())
        if not self.scene.is_editable or state.tailor_picks == text:
            return False
        state.tailor_picks = text
        return True

    def restore_picks(self):
        """Take the picks the scene holds, those of this run of the mode."""
        self.clear()
        self.suggestions = []
        self.fold_welded = set()
        text = get_addon_data(self.scene).state.tailor_picks if has_addon_data(self.scene) else ""
        held = json.loads(text) if text else {}
        if held.get("run") != self.run:
            return
        sides = [None if run is None or run[0] not in self.pieces else _Side(*run)
                 for run in (held["a"], held["b"])]
        self.side_a, self.side_b = sides
        self.notches = [tuple(n) for n in held["notches"]]
        self.pending = held["pending"]
        self.notch_mode = held["notch_mode"]
        self.reverse, self.stride = held["reverse"], held["stride"]
        self.ease_mode, self.ease_power = held["ease"], held["power"]
        self.pleated = held["pleated"]
        self.fold_welded = {tuple(uuids) for uuids in held["fold_welded"]}
        self.update_preview()
        if held["editing"]:
            a, b, chain_a, chain_b = held["editing"]
            self.editing = (a, b, tuple(chain_a), tuple(chain_b))  # sync loads its runs
        if held["find"] is not None:
            self._find_again(held["find"])

    @staticmethod
    def _ghost(item):
        """What names a found seam: where its two runs begin."""
        return [[item["object_a"], *item["vertices_a"][:2]], [item["object_b"], *item["vertices_b"][:2]]]

    def _drop_notches(self):
        """No notches, and none being placed."""
        self.notches = []
        self.pending = {"A": None, "B": None}
        self.notch_mode = False
        self.hover_notch = None

    # -- picking -----------------------------------------------------------

    def find_blockers(self):
        """The objects that can hide a piece: every other mesh that shows as a
        surface. The finished view lies on the pieces and hides none."""
        from ...mesh_ops import finished_ops

        views = finished_ops.finished_views(self.scene)
        self.blockers = [
            obj.name for obj in bpy.context.view_layer.objects
            if obj.type == "MESH" and obj.name not in self.pieces
            and obj.display_type in {"SOLID", "TEXTURED"} and obj.visible_get()
            and obj not in views
        ]

    def cast(self, origin, direction):
        """How far along the ray the nearest piece or other object is, or None."""
        hit = self.raycast(origin, direction)
        best = None if hit is None else (Vector(hit[2]) - Vector(origin)).dot(direction)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for name in self.blockers:
            obj = bpy.data.objects.get(name)
            if obj is None or not len(obj.data.polygons):
                continue
            to_local = obj.matrix_world.inverted_safe()
            ok, loc, _n, _f = obj.ray_cast(
                to_local @ Vector(origin), to_local.to_3x3() @ Vector(direction),
                depsgraph=depsgraph)
            if ok:
                dist = (obj.matrix_world @ loc - Vector(origin)).dot(direction)
                best = dist if best is None else min(best, dist)
        return best

    def raycast(self, origin, direction):
        """``(piece name, face index, location)`` of the nearest hit."""
        best = None
        for name, piece in self.pieces.items():
            loc, _n, face, dist = piece.bvh.ray_cast(Vector(origin), Vector(direction))
            if loc is not None and (best is None or dist < best[3]):
                best = (name, int(face), np.array(loc[:], dtype=np.float64), dist)
        return None if best is None else best[:3]

    def pick(self, view, mouse, inner=False):
        """``(piece name, edge)`` a click at *mouse* means, or None: the
        nearest pattern edge in reach that nothing covers, or with *inner* the
        mesh line under the pointer."""
        if inner:
            origin, direction = view.ray(mouse)
            hit = self.raycast(origin, direction)
            if hit is None or view.covered(hit[2], self.cast):
                return None
            return hit[0], self.pieces[hit[0]].edge_at(hit[1], hit[2])
        segments, starts = self._outlines()
        for k, _dist, point in view.near(segments, mouse):
            if not view.covered(point, self.cast):
                at = int(np.searchsorted(starts, k, side="right")) - 1
                name, piece = list(self.pieces.items())[at]
                return name, int(piece.outline[k - starts[at]])
        return None

    def _outlines(self):
        """The pattern edges of all pieces as segments (N, 2, 3), and where those of
        each piece begin. Kept while the pieces are the same: every move of the
        pointer asks."""
        pieces = list(self.pieces.values())
        if self._outlined is None or self._outlined[0] != pieces:
            segments = [piece.pos[piece.edges[piece.outline]] for piece in pieces]
            self._outlined = (pieces, np.concatenate(segments) if segments else np.zeros((0, 2, 3)),
                              np.cumsum([0] + [len(s) for s in segments[:-1]]))
        return self._outlined[1:]

    def pick_notch(self, view, mouse):
        """``(piece name, vertex)`` of the picked runs nearest *mouse*, or
        None. The runs are drawn over everything, so nothing covers them."""
        found = []
        for side in (self.side_a, self.side_b):
            points = None if side is None else self.side_points(side)
            if points is None:
                continue
            xy, w = view.project(points)
            dist = np.where(w > 1e-6, np.linalg.norm(xy - mouse, axis=1), np.inf)
            k = int(np.argmin(dist))
            if dist[k] <= view.reach:
                found.append((dist[k], side.name, side.chain()[k]))
        return min(found)[1:] if found else None

    def run_at(self, name, edge):
        """The run through *edge* of a piece as a _Side, or None."""
        piece = self.refresh_piece(name)
        if piece is None or edge >= len(piece.edges):
            return None
        verts, closed = seam_pick.grow_run(
            edge, piece.edges, piece.kinds, piece.pos,
            adjacency=piece.adjacency(int(piece.kinds[edge])))
        return _Side(name, verts, closed, int(piece.kinds[edge]))

    def set_hover(self, hit):
        if hit is not None and self.hover is not None and self.hover[:2] == tuple(hit) \
                and self.refresh_piece(hit[0]) is not None and self.hover is not None:
            return  # The same edge: its run is known.
        side = None if hit is None else self.run_at(*hit)
        self.hover = None if side is None else (*hit, side)

    def say(self, text, error=False, icon=None):
        self.message = text
        self.message_icon = "warn" if error else icon
        self.message_is_error = error
        self.message_time = time.monotonic()

    def click_run(self, hit, extend=False):
        """A click on the edge *hit* ``(piece name, edge)``. Returns a message
        for the operator's report, or "" when it worked."""
        if hit is None:
            return ""
        if self.editing:
            self.clear()  # A run is the first of the next seam.
        elif extend:
            return self._extend(*hit)
        side = self.run_at(*hit)
        if side is None:
            return self._fail(iface_("That piece is gone"))
        if len(side.verts) < 2:
            return self._fail(iface_("No edge there"))
        if self._is_picked(side, self.side_a):
            # Clicked again, a picked run is let go. On one piece the other
            # run stays as A, so a wrong A costs one click.
            self.side_a = None
            if self.side_b is not None and self.side_b.name == side.name:
                self.side_a, self.side_b = self.side_b, None
        elif self._is_picked(side, self.side_b):
            self.side_b = None
        elif self.slot_for(side) == "A":
            self.side_a = side
            if side.overlaps(self.side_b):
                self.side_b = None
        else:
            self.side_b = side
        self._drop_notches()
        self.reverse = None
        self.say("")
        self.update_preview()
        return ""

    @staticmethod
    def _is_picked(side, picked):
        return (picked is not None and side.name == picked.name
                and set(side.verts) == set(picked.verts))

    def slot_for(self, side):
        """Which side a click on the run *side* sets: "A" or "B". Both runs may
        be on one piece, as the two sides of a dart: a second run that shares
        no edge with A is B."""
        a, b = self.side_a, self.side_b
        if a is None or self.editing or side.overlaps(a):
            return "A"
        # Two pieces are picked: a run on the piece of A replaces A.
        if b is not None and b.name != a.name and side.name == a.name:
            return "A"
        return "B"

    def run_length(self, side):
        if side.length is None:
            pts = self.side_points(side, cut=True)
            side.length = 0.0 if pts is None else float(
                np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        return side.length

    def _fail(self, text):
        self.say(text, error=True)
        return text

    def _extend(self, name, edge):
        piece = self.refresh_piece(name)
        sides = [s for s in (self.side_a, self.side_b) if s is not None and s.name == name]
        if piece is None or not sides:
            return self._fail(iface_("Pick a run on this piece first"))
        # On one piece the run the edge continues is meant. Where both meet at
        # the edge, the last picked one is.
        for side in reversed(sides):
            got = seam_pick.extend_run(side.verts, side.closed, edge, piece.edges)
            if got is None:
                continue
            longer = _Side(name, got[0], got[1], side.kind)
            if not any(longer.overlaps(s) for s in sides if s is not side):
                break
        else:
            return self._fail(iface_("That edge does not continue the run"))
        side.verts, side.closed = [int(v) for v in got[0]], bool(got[1])
        side.lines = None
        side.length = None
        self._drop_notches()
        self.update_preview()
        return ""

    def click_notch(self, hit):
        """A click on the vertex *hit* ``(piece name, vertex)`` of a picked run."""
        if hit is None:
            return ""
        name, vertex = hit
        on = [(k, s) for k, s in (("A", self.side_a), ("B", self.side_b))
              if s is not None and s.name == name and vertex in s.chain()]
        if not on:
            return self._fail(iface_("Click a vertex on the picked run"))
        # A vertex of both runs, the tip of a dart, goes to the side still open.
        key, side = next(((k, s) for k, s in on if self.pending[k] is None), on[0])
        self.pending[key] = side.chain().index(vertex)
        if self.pending["A"] is not None and self.pending["B"] is not None:
            self.notches.append((self.pending["A"], self.pending["B"]))
            self.pending = {"A": None, "B": None}
            if not self.update_preview():
                self.notches.pop()
                self.update_preview()
                return self._fail(self.message)
        self.say("")
        return ""

    # -- preview -----------------------------------------------------------

    def side_points(self, side, cut=False):
        """The run's vertices where they are placed, or on the cloth's flat
        pattern with *cut*."""
        piece = self.refresh_piece(side.name)
        if piece is None:
            return None
        chain = side.chain()
        if max(chain) >= len(piece.pos):
            return None
        return (piece.cut if cut else piece.pos)[chain]

    def update_preview(self):
        """Recompute the tie lines. False when the notches do not work."""
        self.preview = None
        self.preview_lines = None
        if self.side_a is None or self.side_b is None:
            return True
        pa = self.side_points(self.side_a)
        pb = self.side_points(self.side_b)
        if pa is None or pb is None:
            return True
        try:
            self.preview = seam_pick.ordered_ties_preview(
                pa, pb, notches=self.notches, stride=self.stride, reverse=self.reverse,
                ease="uniform" if self.pleated else self.ease_mode,
                power=self.ease_power, pleated=self.pleated,
                cut_a=self.side_points(self.side_a, cut=True),
                cut_b=self.side_points(self.side_b, cut=True),
            )
        except ValueError as exc:
            self.say(str(exc), error=True)
            return False
        self.preview["pa"], self.preview["pb"] = pa, pb
        segs = self.preview["segments"]
        # The sides of a dart meet at its tip: that tie is no pair of cloths.
        apart = segs[np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1) > 0.0] \
            if self.side_a.name == self.side_b.name else segs
        self.preview["gap"] = seam_math.gap_status(
            apart[:, 0], apart[:, 1], self.keep_gap(),
            max(self.run_length(self.side_a), self.run_length(self.side_b)))
        ties = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)
        self.preview_lines = _Lines(
            segs.reshape(-1, 3), colors=np.repeat(tension_colors(ties), 2, axis=0))
        return True

    def keep_gap(self):
        """The separation the solver keeps between the two picked pieces."""
        from ...mesh_ops import snap_ops

        gap_a, gap_b = snap_ops._get_pair_contact_gaps(
            self.scene, self.object(self.side_a.name), self.object(self.side_b.name))
        return (gap_a + gap_b) * 1.1 + 1e-5

    def toggle_reverse(self):
        if self.preview is None:
            return
        self.reverse = not self.preview["reverse"]
        self.update_preview()

    def swap(self):
        """Exchange sides A and B."""
        self.side_a, self.side_b = self.side_b, self.side_a
        self.notches = [(j, i) for i, j in self.notches]
        self.pending = {"A": self.pending["B"], "B": self.pending["A"]}
        self.reverse = None
        self.update_preview()

    def clear(self):
        """Nothing picked, nothing selected, and the next seam starts plain."""
        self.side_a = self.side_b = self.editing = None
        self._drop_notches()
        self.reverse, self.pleated = None, False
        self.stride, self.ease_mode, self.ease_power = 1, "uniform", 2.0
        self.update_preview()
        self.say("")

    # -- sew and committed seams ------------------------------------------

    def sew(self):
        """Sew the picked runs, or the found seams that are kept. The seam
        sewn is then the selected one. Returns its name; raises ValueError."""
        from ...mesh_ops import seam_ops

        if self.suggestions:
            return self.sew_kept()
        if self.editing or self.side_a is None or self.side_b is None or self.preview is None:
            raise ValueError(iface_("Pick the two runs of the seam first"))
        obj_a = self.object(self.side_a.name)
        obj_b = self.object(self.side_b.name)
        pair, index = seam_ops.add_seam(
            self.scene, obj_a, self.side_a.chain(), obj_b, self.side_b.chain(),
            reverse=None if self.pleated else self.preview["reverse"], notches=self.notches,
            stride=self.stride, ease="uniform" if self.pleated else self.ease_mode,
            ease_power=self.ease_power, pleated=self.pleated,
        )
        name = self._activate(pair, index)
        self.clear()
        self.hover_nothing()
        self.editing = self.panel_seam = _seam_key(pair, seam_ops.read_seams(pair)[index])
        self.sync()
        self.say(iface_("Sewn {name}").format(name=name))
        return name

    def _activate(self, pair, index):
        """Make seam *index* of *pair* the one the panel edits. Returns its name."""
        from ...mesh_ops import seam_ops

        state = get_addon_data(self.scene).state
        state.merge_pairs_index = next(k for k, p in enumerate(state.merge_pairs) if p == pair)
        pair.seams_index = index
        return seam_ops.read_seams(pair)[index]["name"]

    # -- the selected seam -------------------------------------------------

    def selected(self):
        """The committed item of the selected seam, or None."""
        return next((c for c in self.committed if c["key"] == self.editing), None)

    def _pair_of(self, item):
        return get_addon_data(self.scene).state.merge_pairs[item["pair"]]

    def select_seam(self, index):
        """Select committed seam *index*, in the panel too. Returns its name."""
        item = self.committed[index]
        self.clear()
        self._activate(self._pair_of(item), item["seam"])
        self.editing = self.panel_seam = item["key"]
        self._load_selected()
        return item["name"]

    def _load_selected(self):
        """Show the selected seam's runs and settings, as they are stored."""
        from ...mesh_ops import seam_ops

        item = self.selected()
        if item is None:
            self.clear()
            return
        seam = seam_ops.read_seams(self._pair_of(item))[item["seam"]]
        sides = []
        for name, run in zip(item["pieces"], (seam["a"], seam["b"])):
            closed = len(run) > 2 and run[0] == run[-1]
            sides.append(_Side(name, run[:-1] if closed else run, closed, seam_pick.BOUNDARY))
        self.side_a, self.side_b = sides
        self.notches = [tuple(n) for n in seam["notches"]]
        self.reverse, self.stride = bool(seam["reverse"]), int(seam["stride"])
        self.ease_mode, self.ease_power = seam["ease"], float(seam["ease_power"])
        self.pleated = "at" in seam
        self.loaded = self.editing
        self.update_preview()

    def store_selected(self):
        """Write what was changed to the selected seam. True when anything
        was; raises ValueError, and shows the seam as it is, when refused."""
        from ...mesh_ops import seam_ops

        item = self.selected()
        if item is None:
            return False
        pair = self._pair_of(item)
        seam = seam_ops.read_seams(pair)[item["seam"]]
        if self.pleated:
            changes = {} if "at" in seam else {"pleated": True}
        elif "at" in seam:
            changes = {"pleated": False}
        else:
            wanted = {"reverse": bool(self.reverse), "notches": [list(n) for n in self.notches],
                      "ease": self.ease_mode, "ease_power": self.ease_power}
            changes = {k: v for k, v in wanted.items() if seam[k] != v}
        if not changes:
            return False
        try:
            seam_ops.update_seam(self.scene, pair, item["seam"], **changes)
        except ValueError:
            self._load_selected()
            raise
        self.sync()
        return True

    def cycle_ease(self):
        """Next ease mode of the seam that is picked or selected."""
        modes = seam_math.EASE_MODES
        self.ease_mode = modes[(modes.index(self.ease_mode) + 1) % len(modes)]
        self.update_preview()
        return self.ease_mode

    def toggle_pleats(self):
        """Turn pleated ties on or off. Returns the new state."""
        self.pleated = not self.pleated
        self.reverse = None
        if self.pleated:
            self._drop_notches()
            self.ease_mode = "uniform"
        self.update_preview()
        return self.pleated

    def auto_notch(self, corner_deg=35.0):
        """Notches at the matching corners of the two picked runs. Returns
        how many; 0 when the runs do not have the same corners."""
        from ...core.seam import auto_notches

        if self.preview is None:
            return 0
        pa, pb = self.preview["pa"], self.preview["pb"]
        n = len(pb)
        found = auto_notches(pa, pb[::-1] if self.preview["reverse"] else pb, corner_deg)
        if not found:
            self.say(iface_("The two runs do not have the same corners; no notch was added"), error=True)
            return 0
        if self.preview["reverse"]:
            found = [(i, n - 1 - j) for i, j in found]
        old = self.notches
        self.notches = [(int(i), int(j)) for i, j in found]
        if not self.update_preview():
            self.notches = old
            self.update_preview()
            return 0
        self.say(iface_("Notched {count} corners").format(count=len(found)))
        return len(found)

    # -- suggested seams ---------------------------------------------------

    def find_suggestions(self, quiet=False):
        """:meth:`find_steps` run to its end."""
        return drain(self.find_steps(quiet=quiet))

    def _find_again(self, dropped):
        """Search again after a change. *dropped*: the ghosts that are not kept, None for
        those that are not now. With ``find_later`` it is left to :meth:`find_again_steps`."""
        self.to_find = (dropped,)
        if not self.find_later:
            drain(self.find_again_steps())

    def find_again_steps(self, job=None):
        """Steps of the search that is left."""
        (dropped,), self.to_find = self.to_find, None
        yield from self.find_steps(job, quiet=True)
        for ghost in self.suggestions if dropped is not None else ():
            ghost["keep"] = self._ghost(ghost) not in dropped

    def find_steps(self, job=None, quiet=False):
        """Steps that look for seams to sew (Find Seams) and show them as dashed ghosts,
        kept unless their ties run through the body, as at a waist or a hem.
        They give how many were found. Those shown before stay until then."""
        from ...mesh_ops import seam_ops

        self.to_find = None
        dropped = [self._ghost(g) for g in self.suggestions if not g["keep"]] if quiet else []
        try:
            found = yield from seam_ops.suggest_seams_steps(self.scene, None, job=job)
        except ValueError as exc:
            self.suggestions, self.hover_suggestion = [], None
            if not quiet:
                self.say(str(exc), error=True)
            return 0
        shown = []
        for item in found:
            yield
            pa = self.pieces.get(item["object_a"])
            pb = self.pieces.get(item["object_b"])
            if pa is None or pb is None:
                continue
            ties = seam_pick.ordered_ties_preview(
                pa.pos[item["vertices_a"]], pb.pos[item["vertices_b"]],
                stride=max(1, len(item["vertices_a"]) // _GHOST_TIES),
                cut_a=pa.cut[item["vertices_a"]], cut_b=pb.cut[item["vertices_b"]])
            segs = ties["segments"]
            shown.append({
                **item, "segments": segs, "keep": self._ghost(item) not in dropped and not item["through_body"],
                "lines": _Lines(dashes(segs).reshape(-1, 3)),
                "runs": (_Lines(pa.pos[item["vertices_a"]], strip=True),
                         _Lines(pb.pos[item["vertices_b"]], strip=True)),
            })
        self.suggestions, self.hover_suggestion = shown, None
        if not quiet:
            self.clear()
            if not self.suggestions:
                self.say(iface_("No matching borders found"))
        return len(self.suggestions)

    def toggle_ghost(self, index):
        """Keep or drop found seam *index*."""
        ghost = self.suggestions[index]
        ghost["keep"] = not ghost["keep"]
        self.say("")

    def sew_kept(self):
        """:meth:`sew_kept_steps` run to its end."""
        return drain(self.sew_kept_steps(Job("")))

    def sew_kept_steps(self, job):
        """Steps that sew the found seams that are kept. They give what was sewn, in words;
        they raise ValueError when nothing was."""
        from ...mesh_ops import seam_ops

        kept = [g for g in self.suggestions if g["keep"]]
        if not kept:
            raise ValueError(iface_("Keep a found seam first"))
        sewn, refused = yield from seam_ops.sew_found_steps(self.scene, kept, job)
        if not sewn:
            raise ValueError(refused[0])
        self.suggestions, self.hover_suggestion = [], None
        self._activate(*sewn[-1])
        self.clear()
        yield from sliced(self._sync_steps(), member_index)
        text = (iface_("Sewn {n} seams") if len(sewn) != 1 else iface_("Sewn {n} seam")).format(n=len(sewn))
        self.say(" ".join([text, *refused]), error=bool(refused))
        return text

    def find_hover_suggestion(self, view, mouse):
        """The found seam a click means: the one whose mark is under the
        pointer, else the one with the nearest tie."""
        marks = [(view.distance([[m, m]], mouse), k) for k, m in (
            (k, item["segments"][len(item["segments"]) // 2][0]) for k, item in enumerate(self.suggestions))]
        if marks and min(marks)[0] < np.inf:
            return min(marks)[1]
        near = [(view.distance(self.suggestions[k]["segments"], mouse), k) for k in view.in_reach(self.suggestions, mouse)]
        # Within a few pixels of each other, the better score wins.
        near = [(round(d / 4.0), -self.suggestions[k]["score"], k) for d, k in near if d < np.inf]
        return min(near)[2] if near else None

    def remove_seam(self):
        """Remove the seam under the pointer, else the selected one. Returns
        its name, "" without one."""
        item = self.selected() if self.hover_seam is None else self.committed[self.hover_seam]
        self.hover_seam = None
        return "" if item is None else self._remove(item)

    def _remove(self, item):
        from ...mesh_ops import seam_ops

        state = get_addon_data(self.scene).state
        pair = state.merge_pairs[item["pair"]]
        seam_ops.remove_seam(self.scene, pair, item["seam"])
        self.sync()
        self.say(iface_("Removed {name}").format(name=item["name"]))
        return item["name"]

    @object_index()             # and for its object
    @member_index()             # every piece, and both of each seam, is asked for its group
    def sync(self):
        """Bring the pieces, the committed seam lines and the suggestions in
        line with the scene. A seam keeps its hover only while it stays."""
        drain(self._sync_steps())

    def _sync_steps(self):
        """Steps of :meth:`sync`, one for each pair whose seams are laid out anew."""
        from ...mesh_ops import seam_ops

        stale = self.stale
        if stale:
            # The data under every piece and pick was read again.
            self.stale = False
            self.pieces.clear()
            self.committed, self._committed_keys = [], {}
            self.hover_nothing()
            self.reconcile_pieces()
            self.restore_picks()
        changed = self.reconcile_pieces()
        self.find_blockers()
        hovered, folding = (
            self.committed[k]["key"] if k is not None and k < len(self.committed) else None
            for k in (self.hover_seam, self.hover_fold))
        out = []
        keys = {}
        pairs = []
        if has_addon_data(self.scene):
            pairs = get_addon_data(self.scene).state.merge_pairs
        # A Weld turned off elsewhere is no longer the one Fold turned on.
        self.fold_welded &= {(p.object_a_uuid, p.object_b_uuid) for p in pairs if p.weld}
        drawn = {}
        for c in self.committed:
            drawn.setdefault(c["pair"], []).append(c)
        # By number, and none held over a yield: a pair may be removed there.
        pi = -1
        while (pi := pi + 1) < len(pairs):
            pair = pairs[pi]
            raw = pair.seams_json
            if not raw:
                continue
            source, target = seam_ops.pair_roles(self.scene, pair)
            if source is None:
                continue
            pa = self.refresh_piece(source.name)
            pb = self.refresh_piece(target.name)
            if pa is None or pb is None:
                continue
            key = (pair.object_a_uuid, pair.object_b_uuid, raw, pair.weld, pa.stamp, pb.stamp)
            keys[pi] = key
            old = drawn.get(pi)
            if self._committed_keys.get(pi) == key and old:
                out.extend(old)
                continue
            for si, seam in enumerate(seam_ops.read_seams(pair)):
                if seam_ops._mesh_issue(seam, source, target):
                    self.say(iface_(
                        "Seam '{name}' no longer fits its pieces; remove it and sew it again"
                    ).format(name=seam["name"]), error=True)
                    continue
                try:
                    _ind, _w, src, tgt, _over = seam_ops._seam_rows(
                        seam, (pa.pos, pa.cut), (pb.pos, pb.cut))
                except ValueError as exc:
                    self.say(str(exc), error=True)
                    continue
                segs = np.stack([np.array(src), np.array(tgt)], axis=1)
                fold = seam_ops.fold_mark(seam, source, pa.pos) if pair.weld else None
                frame = seam_ops.seam_fold_frame(seam, source, pa.pos)
                out.append({
                    "pair": pi, "seam": si, "name": seam["name"] or f"Seam {si + 1}",
                    "key": _seam_key(pair, seam),
                    "segments": segs, "lines": _Lines(segs.reshape(-1, 3)),
                    "color": PALETTE[len(out) % len(PALETTE)],
                    "angle": seam["fold_angle"], "fold": fold, "frame": frame, "weld": pair.weld,
                    "pieces": (source.name, target.name),
                    "edges": {(obj.name, frozenset(e))
                              for obj, run in ((source, seam["a"]), (target, seam["b"]))
                              for e in zip(run, run[1:])},
                })
            yield
        changed |= keys != self._committed_keys
        self.committed = out
        self._committed_keys = keys
        self.hover_seam = next(
            (k for k, c in enumerate(out) if c["key"] == hovered), None)
        self.hover_fold = next(
            (k for k, c in enumerate(out) if c["key"] == folding and self.shows_fold(c)), None)
        if self.fold_drag is not None and all(c["key"] != self.fold_drag[0] for c in out):
            self.fold_drag = None
        # Another seam clicked in the panel's list becomes the selected one.
        active = self._panel_seam()
        if active is not None and active != self.panel_seam and not stale and self.selected() is not None:
            self.editing = active
        self.panel_seam = active
        if self.editing and (changed or stale or self.loaded != self.editing or self.side_a is None):
            self._load_selected()
        if changed and self.suggestions:
            self._find_again(None)
        elif self.to_find is not None and not self.find_later:
            drain(self.find_again_steps())  # one that waited: what follows acts on the seams shown

    def _panel_seam(self):
        """The key of the seam the panel edits, or None."""
        if not has_addon_data(self.scene):
            return None
        state = get_addon_data(self.scene).state
        return next((c["key"] for c in self.committed if c["pair"] == state.merge_pairs_index
                     and c["seam"] == state.merge_pairs[c["pair"]].seams_index), None)

    def seam_on(self, name, edge):
        """The committed seam that sews *edge* of a piece, or None."""
        ends = name, frozenset(self.pieces[name].edges[edge].tolist())
        return next((k for k, c in enumerate(self.committed) if ends in c["edges"]), None)

    def find_hover_seam(self, view, mouse):
        """The committed seam whose tie is nearest the mouse in pixels, of
        those that nothing covers there."""
        near = []
        reached = set(view.in_reach(self.committed, mouse))
        for k, item in enumerate(self.committed):
            if self.shows_fold(item):
                dist = view.distance(self.fold_arc(item, view)[0], mouse)
                near += [(dist, k)] if dist < np.inf else []
            if k not in reached:
                continue
            for _k, dist, point in view.near(item["segments"], mouse):
                if not view.covered(point, self.cast):
                    near.append((dist, k))
                    break
        return min(near)[1] if near else None

    def shows_fold(self, item):
        """Whether the fold of a seam is drawn: one that folds, and the
        selected one also while it is flat."""
        return item["frame"] is not None and item["weld"] and bool(
            item["angle"] or item["key"] == self.editing)

    def fold_arc(self, item, view):
        """``(segments, degrees)`` of the fold drawn for a seam; while it is
        dragged, the angle under the pointer."""
        point, away, front, radius = item["frame"]
        if item["key"] == self.editing:
            radius = max(radius, FOLD_PIXELS * _scale() * view.pixel(point))
        angle = item["angle"]
        if self.fold_drag is not None and self.fold_drag[0] == item["key"] and self.fold_drag[1] is not None:
            angle = self.fold_drag[1]
        return seam_fold.mark(point, away, front, angle, radius), angle

    def find_hover_fold(self, view, mouse):
        """The selected seam when the pointer is on its fold arc, or None. The
        arc of another seam selects that seam, as its ties do."""
        item = self.selected()
        if item is None or not self.shows_fold(item) \
                or view.distance(self.fold_arc(item, view)[0], mouse) == np.inf:
            return None
        return self.committed.index(item)

    def drag_fold(self, view, mouse, fine=False):
        """Turn the fold being dragged to the angle whose arc ends nearest
        *mouse*."""
        key = self.fold_drag[0]
        item = next(c for c in self.committed if c["key"] == key)
        angles = np.arange(-180, 181, 1 if fine else FOLD_STEP)
        point, away, front, _radius = item["frame"]
        arc, before = self.fold_arc(item, view)
        # It stops at 180 instead of jumping to the other side.
        angles = angles[np.abs(angles - before) <= 120]
        start, tip = arc[-1]
        turn = np.radians(angles)[:, None]
        xy, _w = view.project(point + np.linalg.norm(tip - start) * (np.sin(turn) * front - np.cos(turn) * away))
        self.fold_drag = key, float(angles[int(np.argmin(np.linalg.norm(xy - mouse, axis=1)))])

    def end_drag(self):
        """Store the dragged fold. An arc that was only clicked flips, and a
        flat one stands up. Returns the seam's name; raises ValueError."""
        (key, angle), self.fold_drag = self.fold_drag, None
        index = next(k for k, c in enumerate(self.committed) if c["key"] == key)
        if angle is not None:
            return self.set_fold(index, angle)
        return self.flip_fold(index) if self.committed[index]["angle"] else self.set_fold(index, 90.0)

    def set_fold(self, index, angle):
        """Rest committed seam *index* at *angle* degrees toward the front of
        A. A stitched seam rests at an angle only while the pair's Weld is on, so
        Weld comes on with its first fold, and goes back to what it was with the
        last. A welded seam folds by itself.
        Returns the seam's name; raises ValueError."""
        from ...mesh_ops import seam_ops

        item = self.committed[index]
        pair = self._pair_of(item)
        seam_ops.update_seam(self.scene, pair, item["seam"], fold_angle=angle,
                             fold_side=self.object(item["pieces"][0]))
        self.say("")
        uuids = pair.object_a_uuid, pair.object_b_uuid
        if angle and not pair.weld and not seam_ops.one_cloth(seam_ops.read_seams(pair)[item["seam"]]):
            pair.weld = True
            self.fold_welded.add(uuids)
            self.say(iface_("Bends as One is on"), icon="bend_one")
        elif not any(s["fold_angle"] for s in seam_ops.read_seams(pair)):
            if pair.weld and uuids in self.fold_welded:
                pair.weld = False
                self.say(iface_("Bends as One is off"), icon="bend_one")
            self.fold_welded.discard(uuids)
        self.sync()
        return item["name"]

    def hover_at(self, view, mouse, inner=False):
        """Find what a click at *mouse* would do. One thing lights up: a found
        seam, a fold arc, a point to notch, a run or a sewn seam."""
        self.hover_suggestion = self.hover_fold = self.hover_seam = self.hover_notch = None
        hit = None
        if self.notch_mode:
            self.hover_notch = self.pick_notch(view, mouse)
        elif not inner:
            self.hover_suggestion = self.find_hover_suggestion(view, mouse)
            if self.hover_suggestion is None:
                self.hover_fold = self.find_hover_fold(view, mouse)
        if self.hover_notch is None and self.hover_suggestion is None and self.hover_fold is None \
                and not self.notch_mode:
            hit = self.pick(view, mouse, inner)
            if hit is not None and not inner and (self.side_a is None or self.editing):
                # A border that is sewn stands for its seam. The border of the
                # selected seam is a run again, to be sewn once more.
                on = self.seam_on(*hit)
                if on is not None and self.committed[on]["key"] != self.editing:
                    self.hover_seam, hit = on, None
        self.set_hover(hit)
        if hit is None and self.hover_seam is None and not self.notch_mode \
                and self.hover_suggestion is None and self.hover_fold is None:
            self.hover_seam = self.find_hover_seam(view, mouse)

    def hover_nothing(self):
        self.hover = self.hover_notch = self.hover_seam = None
        self.hover_suggestion = self.hover_fold = None

    def flip_fold(self, index):
        """Fold committed seam *index* to its other side. Returns its name;
        raises ValueError."""
        from ...mesh_ops import seam_ops

        item = self.committed[index]
        pair = get_addon_data(self.scene).state.merge_pairs[item["pair"]]
        fold = seam_ops.flip_fold(self.scene, pair, item["seam"])
        self.sync()
        self.say(iface_("Fold of {name}: {angle}").format(name=item["name"], angle=f"{fold:.0f}\u00b0"))
        return item["name"]

    # -- readout -----------------------------------------------------------

    def tools(self):
        """The buttons that have something to do now, in their order."""
        if self.suggestions:
            return ["clear", "leave"]
        if self.preview is None:
            return ["clear" if self.side_a or self.side_b else "find", "leave"]
        out = ["pleat"] if self.pleated else ["notch", "auto", "reverse", "ease", "pleat"]
        if not self.editing:
            return [*out, "swap", "clear", "leave"]
        item = self.selected()
        if item is not None and item["frame"] is not None:
            out.append("fold")
        return [*out, "bring", "remove", "leave"]

    def ready(self):
        """Whether Enter sews now."""
        if self.suggestions:
            return any(g["keep"] for g in self.suggestions)
        return self.preview is not None and not self.editing

    def step(self):
        """0: pick A, 1: pick B, 2: ready to sew."""
        if self.side_a is None or self.editing:
            return 0
        if self.side_b is None:
            return 1
        return 2

    def warnings(self):
        """Icon names of what to look at before sewing."""
        out = []
        p = self.preview
        if p is None:
            return out
        level = "pleated" if self.pleated else seam_math.ease_level(p["ease_percent"])
        if level in ("heavy", "mismatch"):
            out.append("ease_" + level)
        if p["gap"] == "too_close":
            out.append("gap_close")
        elif p["gap"] == "far":
            out.append("gap_far")
        return out

    def cursor(self, over_button):
        """The mouse cursor that tells what a click does here."""
        if over_button:
            return "DEFAULT"
        if any(h is not None for h in (self.fold_drag, self.hover_suggestion, self.hover_fold, self.hover_seam)):
            return "HAND"
        if self.notch_mode:
            return "CROSSHAIR" if self.hover_notch is not None else "DEFAULT"
        if self.hover is not None:
            return "EYEDROPPER"
        return "DEFAULT"


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------

_live: dict = {"session": None, "mode": None, "area": None, "view": None, "pixel": None,
               "modal": None,  # (window manager, timer, window, workspace)
               "buttons": [], "button_hover": None}

# action: (icon, key badge). Which are shown, and in what order, is for
# ``TailorSession.tools`` to say. The ease icon follows the ease mode.
BUTTONS = {
    "find": ("find_seams", "F"),
    "notch": ("notch", "N"),
    "auto": ("notch_auto", "K"),
    "reverse": ("reverse", "R"),
    "ease": ("ease_uniform", "E"),
    "pleat": ("pleat", "P"),
    "fold": ("fold", "D"),
    "swap": ("swap", "S"),
    "bring": ("bring_together", "B"),
    "remove": ("trash", "X"),
    "clear": ("clear", "Bksp"),
    "leave": ("leave", "Esc"),
}

PANEL = (0.06, 0.07, 0.09, 0.90)
PANEL_EDGE = (1.0, 1.0, 1.0, 0.16)
HOT_BG = (0.30, 0.38, 0.55, 1.0)
LIT_BG = (0.62, 0.52, 0.06, 1.0)
DIM = (1.0, 1.0, 1.0, 0.32)
TOAST_SECONDS = 5.0
# The band at the bottom left, in pixels at scale 1: three step cells, then one
# row of tools. A tool is an icon over a caption, or the icon alone where the
# view is too narrow.
STEP_W, ARROW_W, BAND_H, TOOL_W, ICON_W, CAPTION = 68, 12, 78, 50, 36, 11


def _scale():
    return max(0.5, float(bpy.context.preferences.system.ui_scale))


def _polyline(shader, batch, color, width):
    shader.bind()
    if color is not None:
        shader.uniform_float("color", color)
    shader.uniform_float("lineWidth", width)
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    batch.draw(shader)


def _draw_view(session, area):
    if bpy.context.area != area:
        return
    line = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    flat_line = gpu.shader.from_builtin("POLYLINE_FLAT_COLOR")
    sc = _scale()
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("NONE")
    try:
        view = _View(bpy.context.region, bpy.context.region_data)
        for k, item in enumerate(session.committed):
            hot = k == session.hover_seam
            color = (1.0, 0.85, 0.3, 1.0) if hot else item["color"]
            if item["key"] != session.editing:
                _polyline(line, item["lines"].batch(line), color, (3.0 if hot else 1.5) * sc)
            if session.shows_fold(item):
                over = k == session.hover_fold or session.fold_drag is not None and item["key"] == session.editing
                arc = _Lines(session.fold_arc(item, view)[0])
                _polyline(line, arc.batch(line),
                          COLOR_GHOST_HOT if over else COLOR_FOLD, (5.0 if over else 3.0) * sc)
        for k, item in enumerate(session.suggestions):
            hot = k == session.hover_suggestion
            color = COLOR_GHOST_HOT if hot else COLOR_GHOST if item["keep"] else COLOR_GHOST_OFF
            _polyline(line, item["lines"].batch(line), color, (3.0 if hot else 2.0 if item["keep"] else 1.0) * sc)
            if hot:  # Which two borders these are, as clear as picked ones.
                for run, color in zip(item["runs"], (COLOR_A, COLOR_B)):
                    _polyline(line, run.batch(line), COLOR_HOVER, 9.0 * sc)
                    _polyline(line, run.batch(line), color, 5.0 * sc)
        if session.preview_lines is not None:
            _polyline(flat_line, session.preview_lines.batch(flat_line), None, 2.0 * sc)
        for side, color in ((session.side_a, COLOR_A), (session.side_b, COLOR_B)):
            if side is None:
                continue
            piece = session.pieces.get(side.name)
            if piece is None or max(side.verts) >= len(piece.pos):
                continue
            if side.lines is None:
                side.lines = _Lines(piece.pos[side.chain()], strip=True)
            _polyline(line, side.lines.batch(line), color, 5.0 * sc)
        hover = session.hover
        if hover is not None:
            side = hover[2]
            piece = session.pieces.get(side.name)
            if piece is not None and max(side.verts) < len(piece.pos):
                if side.lines is None:
                    side.lines = _Lines(piece.pos[side.chain()], strip=True)
                _polyline(line, side.lines.batch(line), COLOR_HOVER, 9.0 * sc)
                _polyline(line, side.lines.batch(line),
                          COLOR_A if session.slot_for(side) == "A" else COLOR_B, 5.0 * sc)
    finally:
        gpu.state.blend_set("NONE")
        gpu.state.depth_test_set("LESS_EQUAL")


def _project(region, rv3d, co):
    p = view3d_utils.location_3d_to_region_2d(region, rv3d, Vector(co))
    return None if p is None else (p.x, p.y)


def _draw_shape(shader, kind, pts, color):
    batch = batch_for_shader(shader, kind, {"pos": [tuple(p) for p in pts]})
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def _rect(shader, x0, y0, x1, y1, color):
    _draw_shape(shader, "TRI_FAN", [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], color)


def _rrect(shader, x0, y0, x1, y1, color, r):
    """A rounded rectangle with corner radius *r*."""
    r = min(r, (x1 - x0) / 2, (y1 - y0) / 2)
    pts = []
    for cx, cy, a0 in ((x1 - r, y1 - r, 0.0), (x0 + r, y1 - r, 90.0),
                       (x0 + r, y0 + r, 180.0), (x1 - r, y0 + r, 270.0)):
        for k in range(5):
            a = np.radians(a0 + 90.0 * k / 4)
            pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    _draw_shape(shader, "TRI_FAN", [((x0 + x1) / 2, (y0 + y1) / 2)] + pts + [pts[0]], color)


def _frame(shader, x0, y0, x1, y1, fill, edge, r, sc):
    """A rounded panel with a thin lighter edge."""
    _rrect(shader, x0 - sc, y0 - sc, x1 + sc, y1 + sc, edge, r + sc)
    _rrect(shader, x0, y0, x1, y1, fill, r)


def _ring(shader, cx, cy, r, width, frac, color):
    """An arc of a ring from the top, clockwise, covering *frac* of the turn."""
    n = max(2, int(48 * frac))
    pts = []
    for k in range(n + 1):
        a = np.pi / 2 - 2 * np.pi * frac * k / n
        for rr in (r - width, r):
            pts.append((cx + rr * np.cos(a), cy + rr * np.sin(a)))
    _draw_shape(shader, "TRI_STRIP", pts, color)


def _arrow(shader, p, q, color, size=14.0):
    """A filled triangle at pixel *p* pointing toward pixel *q*."""
    d = np.array([q[0] - p[0], q[1] - p[1]], dtype=np.float64)
    n = np.linalg.norm(d)
    if n < 1e-6:
        return
    d /= n
    s = np.array([-d[1], d[0]])
    tip = np.array(p) + d * size * 0.9
    base = np.array(p) - d * size * 0.3
    _draw_shape(shader, "TRIS", [tip, base + s * size * 0.5, base - s * size * 0.5], color)


def _diamond(shader, p, color, r=7.0):
    _draw_shape(shader, "TRI_FAN", [(p[0], p[1] - r), (p[0] + r, p[1]), (p[0], p[1] + r), (p[0] - r, p[1])], color)


def _text(x, y, text, color, size=13):
    blf.size(0, size)
    blf.color(0, *color)
    blf.position(0, x, y, 0)
    blf.draw(0, text)
    # Drawing text turns blending off, and the icon or the panel drawn next
    # would show its transparent pixels as black.
    gpu.state.blend_set("ALPHA")


def _width(text, size):
    blf.size(0, size)
    return blf.dimensions(0, text)[0]


def _icon(name, x0, y0, x1, y1, tint=(1.0, 1.0, 1.0, 1.0)):
    """The custom icon *name* in the box, straight-alpha blended."""
    shader = gpu.shader.from_builtin("IMAGE_COLOR")
    batch = batch_for_shader(
        shader, "TRI_FAN",
        {"pos": ((x0, y0), (x1, y0), (x1, y1), (x0, y1)),
         "texCoord": ((0, 0), (1, 0), (1, 1), (0, 1))})
    shader.bind()
    shader.uniform_sampler("image", icon_texture(name))
    shader.uniform_float("color", tint)
    batch.draw(shader)


def _icon_at(name, cx, cy, size, tint=(1.0, 1.0, 1.0, 1.0)):
    h = size / 2
    _icon(name, cx - h, cy - h, cx + h, cy + h, tint)


# One chip item is ("tag", color, letter), ("icon", name, tint), ("text",
# string, color), ("bar", ease percent) or ("gap",). A chip is rows of items.

def _item_width(item, sc):
    kind = item[0]
    if kind == "tag":
        return 16 * sc
    if kind == "icon":
        return 18 * sc
    if kind == "text":
        return _width(item[1], 12 * sc)
    if kind == "bar":
        return 46 * sc
    return 7 * sc


def _draw_item(flat, item, x, cy, sc):
    kind = item[0]
    if kind == "tag":
        _rrect(flat, x, cy - 8 * sc, x + 16 * sc, cy + 8 * sc, item[1], 4 * sc)
        _text(x + 8 * sc - _width(item[2], 11 * sc) / 2, cy - 4 * sc, item[2], (0.08, 0.08, 0.1, 1), 11 * sc)
    elif kind == "icon":
        _icon_at(item[1], x + 9 * sc, cy, 18 * sc, item[2])
    elif kind == "text":
        _text(x, cy - 4 * sc, item[1], item[2], 12 * sc)
    elif kind == "bar":
        _draw_ease_bar(flat, x, cy, 46 * sc, item[1], sc)
    else:
        _rect(flat, x + 3 * sc, cy - 7 * sc, x + 4 * sc, cy + 7 * sc, PANEL_EDGE)


def _draw_ease_bar(flat, x, cy, w, ease, sc):
    """Ease as a bar: green, amber and red by the ease levels, a marker at the value."""
    h = 6 * sc

    def at(e):
        return x + w * (np.clip(e, -EASE_RANGE, EASE_RANGE) + EASE_RANGE) / (2 * EASE_RANGE)

    for lo, hi, color in (
        (-EASE_RANGE, -EASE_WARN, TIE_RED), (-EASE_WARN, -EASE_OK, TIE_AMBER),
        (-EASE_OK, EASE_OK, TIE_GREEN), (EASE_OK, EASE_WARN, TIE_AMBER),
        (EASE_WARN, EASE_RANGE, TIE_RED),
    ):
        _rect(flat, at(lo), cy - h / 2, at(hi), cy + h / 2, (*color[:3], 0.6))
    m = at(ease)
    _rect(flat, m - 1.5 * sc, cy - h, m + 1.5 * sc, cy + h, (1, 1, 1, 1))


def _chip(flat, x, y, rows, sc, bounds=None, anchor="left"):
    """Draw rows of items in one dark pill with its bottom-left at *(x, y)*
    (``anchor`` ``"center"`` or ``"right"``: that edge); kept inside *bounds* ``(x0, y0, x1,
    y1)``. Returns the pill rectangle."""
    pad, space, row_h = 6 * sc, 5 * sc, 22 * sc
    widths = [sum(_item_width(i, sc) for i in row) + space * (len(row) - 1) for row in rows]
    w = max(widths) + 2 * pad
    h = row_h * len(rows) + 2 * pad - 4 * sc
    if anchor == "center":
        x -= w / 2
    elif anchor == "right":
        x -= w
    if bounds is not None:
        x = min(max(x, bounds[0]), max(bounds[0], bounds[2] - w))
        y = min(max(y, bounds[1]), max(bounds[1], bounds[3] - h))
    _frame(flat, x, y, x + w, y + h, PANEL, PANEL_EDGE, 8 * sc, sc)
    for r, row in enumerate(rows):
        cy = y + h - pad - row_h * (r + 0.5) + 2 * sc
        cx = x + pad
        for item in row:
            _draw_item(flat, item, cx, cy, sc)
            cx += _item_width(item, sc) + space
    return x, y, x + w, y + h


def insets(area, region):
    """``(left, right, top, bottom)`` pixels of the viewport covered by the
    overlapping header, toolbar, sidebar and footer, so the overlay stays clear
    of them."""
    left = right = top = bottom = 0.0
    for r in area.regions:
        if r == region or r.width <= 1 or r.height <= 1:
            continue
        if r.type in {"HEADER", "TOOL_HEADER"} and r.y > region.y + region.height / 2:
            top = max(top, region.y + region.height - r.y)
        elif r.type == "FOOTER" and r.y < region.y + region.height / 2:
            bottom = max(bottom, r.y + r.height - region.y)
        elif r.type == "TOOLS":
            left = max(left, r.x + r.width - region.x)
        elif r.type == "UI":
            right = max(right, region.x + region.width - r.x)
    return left, right, top, bottom


def _captions():
    """The short word under each tool."""
    return {
        "find": iface_("Find"), "swap": iface_("Swap"), "clear": iface_("Clear"),
        "reverse": iface_("Reverse"), "notch": iface_("Notch"), "auto": iface_("Auto Notch"),
        "ease": iface_("Ease"), "pleat": iface_("Pleats"),
        "fold": iface_("Fold"), "bring": iface_("Join"), "remove": iface_("Remove"),
        "leave": iface_("Exit"),
    }


def _tips():
    """One sentence per tool, shown over it on hover."""
    return {
        "find": tip_("Show the borders that match, to keep or drop"),
        "swap": tip_("Swap which run is A and which is B"),
        "clear": tip_("Forget the picked runs"),
        "sew": tip_("Make the seam from the two runs"),
        "reverse": tip_("Flip the direction of run B"),
        "notch": tip_("Pair a point on A with one on B"),
        "auto": tip_("Add a notch at every matching corner"),
        "ease": tip_("Where the extra length of the longer run goes"),
        "pleat": tip_("Run A is pleated: tie its layers as pressed"),
        "fold": tip_("Fold the seam, or lay it flat. Drag its arc for the angle"),
        "bring": tip_("Pull the sewn pieces to the seam"),
        "remove": tip_("Remove this seam"),
        "leave": tip_("Leave Tailor mode"),
    }


def band_layout(session, region_w, sc, inset):
    """``(strip, tools)`` at the bottom left: the rectangle of the steps, and
    ``(action, x0, y0, x1, y1)`` of each tool, in one row. The row stands beside
    the strip, or over it in a view too narrow for the longest one; there the
    tools lose their captions when even that is too wide."""
    left, right, _top, bottom = inset
    x0, y0 = left + 16 * sc, bottom + 16 * sc
    strip = (x0, y0, x0 + (3 * STEP_W + 2 * ARROW_W + 14) * sc, y0 + BAND_H * sc)
    caps = _captions()
    wide = {a: max(TOOL_W * sc, _width(caps[a], CAPTION * sc) + 6 * sc) for a in BUTTONS}
    end = region_w - right - 8 * sc
    # The longest row there can be decides, so the tools keep their place.
    longest = sum(wide.values()) - wide["find"] - wide["swap"] - wide["clear"] + 14 * sc
    x, y = strip[2] + 8 * sc, y0
    if x + longest > end:
        x, y = x0, strip[3] + 8 * sc
        if x + longest > end:
            wide = dict.fromkeys(BUTTONS, ICON_W * sc)
    tools, at = [], x + 7 * sc
    for action in session.tools():
        tools.append((action, at, y, at + wide[action], y + BAND_H * sc))
        at += wide[action]
    return strip, tools


def button_at(x, y):
    for action, x0, y0, x1, y1 in _live["buttons"]:
        if x0 <= x <= x1 and y0 <= y <= y1:
            return action
    return None


def _draw_tools(session, flat, tools, sc):
    """The tools as one row of tiles; the one that is on is lit."""
    if not tools:
        return
    caps = _captions()
    hover = _live["button_hover"]
    x0, y0, x1, y1 = tools[0][1], tools[0][2], tools[-1][3], tools[0][4]
    _frame(flat, x0 - 7 * sc, y0, x1 + 7 * sc, y1, PANEL, PANEL_EDGE, 12 * sc, sc)
    for action, x0, y0, x1, y1 in tools:
        icon, key = BUTTONS[action]
        if action == "ease":
            icon = "ease_" + session.ease_mode
        lit = {"notch": session.notch_mode, "pleat": session.pleated,
               "fold": bool(session.editing and (session.selected() or {}).get("angle"))}.get(action)
        if lit or action == hover:
            _rrect(flat, x0 + sc, y0 + 6 * sc, x1 - sc, y1 - 6 * sc, LIT_BG if lit else HOT_BG, 8 * sc)
        cx = (x0 + x1) / 2
        named = x1 - x0 > ICON_W * sc + 1
        _icon_at(icon, cx, (y0 + y1) / 2 + (5 * sc if named else 0), 30 * sc)
        if named:
            _text(cx - _width(caps[action], CAPTION * sc) / 2, y0 + 12 * sc, caps[action],
                  (1, 1, 1, 0.95), CAPTION * sc)


def _draw_tip(flat, region, sc, inset):
    """What the button under the pointer does, over it, with its key."""
    hover = _live["button_hover"]
    for action, x0, _y0, x1, y1 in _live["buttons"]:
        if action != hover:
            continue
        key = "Enter" if action == "sew" else BUTTONS[action][1]
        rows = [[("text", _tips()[action], (1, 1, 1, 0.95)), ("gap",), ("text", key, (1, 1, 1, 0.6))]]
        bounds = (inset[0] + 4 * sc, 0, region.width - inset[1] - 4 * sc, region.height)
        _chip(flat, (x0 + x1) / 2, y1 + 8 * sc, rows, sc, bounds, anchor="center")


def _ends(session, region, rv3d, side, flat, color, r):
    """Square-ish stops on the first and last vertex of a run."""
    piece = session.pieces.get(side.name)
    if piece is None or max(side.verts) >= len(piece.pos):
        return
    for v in (side.verts[0], side.verts[-1]):
        p = _project(region, rv3d, piece.pos[v])
        if p:
            _diamond(flat, p, color, r)


def strip_steps(session):
    """The three steps of what is being done, as ``(icon, color, caption, hint,
    state)`` with the state "done", "now" or "ahead"."""
    sew = [("sew", TIE_GREEN, iface_("Sew"), iface_("press Enter"))]
    if session.suggestions:
        n = sum(g["keep"] for g in session.suggestions)
        steps = [("find_seams", COLOR_GHOST, iface_("Find"), ""),
                 ("select", COLOR_GHOST, iface_("Pick seams"), iface_("keep or drop")),
                 ("sew", TIE_GREEN, iface_("Sew {n}").format(n=n), iface_("press Enter"))]
        now = 1
    elif session.notch_mode:
        point = iface_("click a point")
        steps = [("run_a", COLOR_A, iface_("Notch A"), point), ("run_b", COLOR_B, iface_("Notch B"), point),
                 *([("ok", TIE_GREEN, iface_("Done"), "")] if session.editing else sew)]
        now = 0 if session.pending["A"] is None else 1
    else:
        run = iface_("click a border")
        steps = [("run_a", COLOR_A, iface_("Pick A"), run), ("run_b", COLOR_B, iface_("Pick B"), run), *sew]
        now = session.step()
    out = [(*step, "done" if k < now else "now" if k == now else "ahead") for k, step in enumerate(steps)]
    if session.ready():
        out[2] = (*steps[2], "now")
    return out


def _draw_strip(session, flat, strip, sc):
    """Bottom left: the three steps as captioned icons. The one to do is framed
    in its colour with a hint under it, a finished one carries a tick, and Sew
    is a green button as soon as it can be pressed. Returns that button."""
    x0, y0, x1, y1 = strip
    _frame(flat, x0, y0, x1, y1, PANEL, PANEL_EDGE, 12 * sc, sc)
    icon, cw, button = 34 * sc, STEP_W * sc, None
    x = x0 + 7 * sc
    for k, (name, color, cap, hint, now) in enumerate(strip_steps(session)):
        cx, top, low = x + cw / 2, y1 - 7 * sc, y0 + 21 * sc
        if k == 2 and session.ready():
            hot = _live["button_hover"] == "sew"
            _rrect(flat, x + 2 * sc, low, x + cw - 2 * sc, top + 2 * sc,
                   (0.18, 0.60, 0.28, 1.0) if hot else (0.12, 0.45, 0.20, 1.0), 9 * sc)
            button = ("sew", x, y0, x + cw, y1)
        elif now == "now":
            _rrect(flat, x + 2 * sc, low, x + cw - 2 * sc, top + 2 * sc, color, 9 * sc)
            _rrect(flat, x + 4 * sc, low + 2 * sc, x + cw - 4 * sc, top, (0.10, 0.11, 0.14, 1.0), 8 * sc)
        tint = {"now": (1, 1, 1, 1), "done": (1, 1, 1, 0.6), "ahead": DIM}[now]
        _icon(name, cx - icon / 2 + 2 * sc, top - icon, cx + icon / 2 - 2 * sc, top - 2 * sc, tint)
        if now == "done":
            _icon("ok", cx + icon / 2 - 14 * sc, top - 14 * sc, cx + icon / 2 + 4 * sc, top + 4 * sc)
        _text(cx - _width(cap, 11 * sc) / 2, low + 4 * sc, cap,
              (1, 1, 1, 1) if now == "now" else (1, 1, 1, 0.55), 11 * sc)
        if now == "now":
            _text(cx - _width(hint, 10 * sc) / 2, y0 + 8 * sc, hint, color, 10 * sc)
        x += cw
        if k < 2:
            _arrow(flat, (x + 1 * sc, (y0 + y1) / 2 + 7 * sc), (x + ARROW_W * sc, (y0 + y1) / 2 + 7 * sc), DIM, 9 * sc)
            x += ARROW_W * sc
    return button


def _draw_message(session, flat, x, y, sc):
    if session.message and time.monotonic() - session.message_time < TOAST_SECONDS:
        color = (1.0, 0.45, 0.4, 1) if session.message_is_error else (0.75, 0.9, 1.0, 1)
        items = ([("icon", session.message_icon, (1, 1, 1, 1))] if session.message_icon else []) + [
            ("text", session.message, color)]
        _chip(flat, x, y, [items], sc)


def _draw_ghost(flat, p, item, hot, sc):
    """The mark of a found seam: a tick while it is kept, an empty ring once
    it is dropped."""
    r = (15 if hot else 12) * sc
    color = COLOR_GHOST_HOT if hot else COLOR_GHOST if item["keep"] else (0.8, 0.8, 0.8, 0.6)
    _rrect(flat, p[0] - r, p[1] - r, p[0] + r, p[1] + r, (0.05, 0.06, 0.08, 0.85), r)
    _ring(flat, p[0], p[1], r, 2.5 * sc, 1.0, color)
    if item["keep"]:
        _icon_at("ok", p[0], p[1], 1.5 * r)


def _stat_rows(session):
    """The figures of the seam being made or selected; the second row only
    when something wants a look."""
    pv = session.preview
    ease = pv["ease_percent"]
    level = "pleated" if session.pleated else seam_math.ease_level(ease)
    white = (1, 1, 1, 1)
    item = session.selected() if session.editing else None
    top = [] if item is None else [("icon", "seam", white), ("text", item["name"], white), ("gap",)]
    top += [
        ("tag", COLOR_A, "A"), ("text", f"{session.run_length(session.side_a):.2f}", white),
        ("tag", COLOR_B, "B"), ("text", f"{session.run_length(session.side_b):.2f}", white),
        ("gap",), ("icon", EASE_ICONS[level], white), ("bar", ease), ("text", f"{ease:+.1f}%", EASE_COLORS[level]),
    ]
    words = {"ease_heavy": iface_("Heavy ease"), "ease_mismatch": iface_("Mismatch"),
             "gap_close": iface_("Too close"), "gap_far": iface_("Far apart")}
    low = [("icon", "notch", white), ("text", str(len(session.notches)), white)] if session.notches else []
    for name in session.warnings():
        low += [("icon", name, white), ("text", words[name], TIE_RED if name == "ease_mismatch" else TIE_AMBER)]
    return [top, low] if low else [top]


def _draw_pixel(session, area):
    ctx = bpy.context
    if ctx.area != area or ctx.region is None or ctx.region_data is None:
        return
    region, rv3d = ctx.region, ctx.region_data
    flat = gpu.shader.from_builtin("UNIFORM_COLOR")
    sc = _scale()
    inset = insets(area, region)
    strip, tools = band_layout(session, region.width, sc, inset)
    over = max([strip[3], *(t[4] for t in tools)]) + 8 * sc
    bounds = (inset[0] + 4 * sc, over, region.width - inset[1] - 4 * sc, region.height - inset[2] - 4 * sc)
    gpu.state.blend_set("ALPHA")
    try:
        # Piece names, dim, at each piece's centre.
        picked = {side.name for side in (session.side_a, session.side_b) if side is not None}
        for name, piece in session.pieces.items():
            p = None if name in picked else _project(region, rv3d, piece.center)
            # A name that lies outside the view is not worth its draw call.
            if p and -12 * sc < p[1] < region.height + 12 * sc:
                w = _width(name, 12 * sc)
                if -w < p[0] - w / 2 < region.width:
                    _text(p[0] - w / 2, p[1], name, (1, 1, 1, 0.35), 12 * sc)
        # Direction arrows and the stops at the run ends.
        sides = ((session.side_a, COLOR_A, "A"), (session.side_b, COLOR_B, "B"))
        if session.preview is not None:
            ends = (
                (session.preview["pa"], COLOR_A),
                (session.preview["pb"][::-1] if session.preview["reverse"] else session.preview["pb"], COLOR_B),
            )
            for pts, color in ends:
                p, q = _project(region, rv3d, pts[0]), _project(region, rv3d, pts[1])
                if p and q:
                    _arrow(flat, p, q, color, 14.0 * sc)
                e = _project(region, rv3d, pts[-1])
                if e:
                    _diamond(flat, e, color, 5.0 * sc)
        else:
            for side, color, _tag in sides:
                piece = None if side is None else session.pieces.get(side.name)
                if piece is not None and max(side.verts) < len(piece.pos):
                    p, q = _project(region, rv3d, piece.pos[side.verts[0]]), _project(region, rv3d, piece.pos[side.verts[1]])
                    if p and q:
                        _arrow(flat, p, q, color, 14.0 * sc)
                    _ends(session, region, rv3d, side, flat, color, 5.0 * sc)
        # Notches: a diamond on each side and a line between them.
        if session.preview is not None:
            chain_a, chain_b = session.preview["pa"], session.preview["pb"]
            for i, j in session.notches:
                pa = _project(region, rv3d, chain_a[i])
                pb = _project(region, rv3d, chain_b[j])
                if pa and pb:
                    _draw_shape(flat, "LINES", [pa, pb], COLOR_NOTCH)
                    _diamond(flat, pa, COLOR_NOTCH, 7.0 * sc)
                    _diamond(flat, pb, COLOR_NOTCH, 7.0 * sc)
        for key, chain_pts in (
            ("A", session.preview["pa"] if session.preview else None),
            ("B", session.preview["pb"] if session.preview else None),
        ):
            idx = session.pending[key]
            if idx is not None and chain_pts is not None:
                p = _project(region, rv3d, chain_pts[idx])
                if p:
                    _diamond(flat, p, COLOR_NOTCH, 7.0 * sc)
        if session.hover_notch is not None:
            name, vertex = session.hover_notch
            p = _project(region, rv3d, session.pieces[name].pos[vertex]) if name in session.pieces else None
            if p:
                _diamond(flat, p, (1, 1, 1, 0.5), 11.0 * sc)
                _diamond(flat, p, COLOR_NOTCH, 7.0 * sc)
        # Found seams: whether each is kept, at its middle tie.
        for k, item in enumerate(session.suggestions):
            p = _project(region, rv3d, item["segments"][len(item["segments"]) // 2][0])
            if p:
                _draw_ghost(flat, p, item, k == session.hover_suggestion, sc)
        # The seam a click would select.
        if session.hover_seam is not None and session.hover_seam < len(session.committed):
            item = session.committed[session.hover_seam]
            p = _project(region, rv3d, item["segments"][len(item["segments"]) // 2][0])
            if p and item["key"] != session.editing:
                _chip(flat, p[0] + 6 * sc, p[1] - 30 * sc, [[
                    ("icon", "seam", (1, 1, 1, 1)), ("text", item["name"], (1.0, 0.85, 0.3, 1.0))]], sc, bounds)
        # The angle at the head of each fold arc, and what a click there does.
        view = _View(region, rv3d)
        for k, item in enumerate(session.committed):
            if not session.shows_fold(item):
                continue
            arc, angle = session.fold_arc(item, view)
            p = _project(region, rv3d, arc[-1][1])
            if p is None:
                continue
            text = f"{abs(angle):.0f}\u00b0"
            hot = k == session.hover_fold or session.fold_drag is not None and item["key"] == session.editing
            if item["key"] == session.editing:
                _rrect(flat, p[0] - 7 * sc, p[1] - 7 * sc, p[0] + 7 * sc, p[1] + 7 * sc,
                       COLOR_GHOST_HOT if hot else COLOR_FOLD, 7 * sc)
            if item["key"] == session.editing:
                # Beyond the head, as seen from the seam, clear of the arc.
                q = _project(region, rv3d, arc[-1][0]) or p
                out = np.array(p) - q
                out = p + out / max(np.linalg.norm(out), 1.0) * 34 * sc
                flip = [("icon", "fold_flip", (1, 1, 1, 1)), ("text", iface_("Flip"), (1, 1, 1, 0.7))]
                click = hot and session.fold_drag is None and angle
                _chip(flat, out[0], out[1] - 15 * sc, [[("text", text, COLOR_FOLD), *(flip if click else [])]], sc, bounds, anchor="center")
            else:
                _text(p[0] + 11 * sc, p[1] + 4 * sc, text, COLOR_FOLD, 13 * sc)
        # Piece chips on the picked runs, away from the seam, and the stats above it.
        mids = []
        for side, color, tag in sides:
            piece = None if side is None else session.pieces.get(side.name)
            ok = piece is not None and max(side.verts) < len(piece.pos)
            mids.append(_project(region, rv3d, piece.pos[side.verts[len(side.verts) // 2]]) if ok else None)
        for (side, color, tag), p, q in zip(sides, mids, mids[::-1]):
            if p is None or session.editing:
                continue
            items = [("tag", color, tag), ("text", side.name, (1, 1, 1, 1))]
            if session.preview is None:
                items.append(("text", f"{session.run_length(side):.2f}", (1, 1, 1, 0.8)))
            left_of = q is not None and p[0] < q[0]
            _chip(flat, p[0] + (-14 if left_of else 14) * sc, p[1] - 11 * sc, [items], sc, bounds,
                  anchor="right" if left_of else "left")
        if session.preview is not None:
            tops = [_project(region, rv3d, pts[k]) for pts in (session.preview["pa"], session.preview["pb"]) for k in (0, -1)]
            tops = [t for t in tops if t]
            if tops:
                top = max(tops, key=lambda t: t[1])
                cx = sum(t[0] for t in tops) / len(tops)
                _chip(flat, cx, top[1] + 16 * sc, _stat_rows(session), sc, bounds, anchor="center")
        # The run a click would pick: its side and length.
        hover = session.hover
        picked = [s for s in (session.side_a, session.side_b) if s is not None and not session.editing]
        if (hover is not None and session.mouse is not None and not session.notch_mode
                and session.hover_suggestion is None
                and not any(s.name == hover[0] and s.verts == hover[2].verts for s in picked)):
            side = hover[2]
            _ends(session, region, rv3d, side, flat, COLOR_HOVER, 6.0 * sc)
            slot = session.slot_for(side)
            mx, my = session.mouse
            items = [("tag", COLOR_A if slot == "A" else COLOR_B, slot),
                     ("text", f"{session.run_length(side):.2f}", (1, 1, 0.9, 1))]
            _chip(flat, mx + 16 * sc, my - 38 * sc, [items], sc, bounds)
        sew = _draw_strip(session, flat, strip, sc)
        _draw_tools(session, flat, tools, sc)
        _live["buttons"] = tools + ([sew] if sew else [])
        _draw_message(session, flat, strip[0], over, sc)
        _draw_tip(flat, region, sc, inset)
    finally:
        gpu.state.blend_set("NONE")


def _on_step(*_args):
    """undo_post / redo_post while the mode runs."""
    session = _live["session"]
    if session is not None:
        session.stale = True


def draws_seams(scene):
    """Whether Tailor mode runs on *scene* and draws its seams itself, so the
    stitch overlay leaves them out."""
    session = _live["session"]
    return session is not None and session.scene_uid == scene.session_uid


def _install_draw(session, area):
    from ...models.groups import invalidate_overlays

    _remove_draw()
    _live["session"], _live["area"] = session, area
    _live["view"] = bpy.types.SpaceView3D.draw_handler_add(
        _draw_view, (session, area), "WINDOW", "POST_VIEW")
    _live["pixel"] = bpy.types.SpaceView3D.draw_handler_add(
        _draw_pixel, (session, area), "WINDOW", "POST_PIXEL")
    invalidate_overlays()
    bpy.app.handlers.undo_post.append(_on_step)
    bpy.app.handlers.redo_post.append(_on_step)


def _remove_draw():
    for key in ("view", "pixel"):
        handle = _live.get(key)
        if handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
        _live[key] = None
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _on_step in handlers:
            handlers.remove(_on_step)
    was, _live["session"], _live["area"] = _live["session"], None, None
    if was is not None:
        from ...models.groups import invalidate_overlays

        invalidate_overlays()  # The stitch overlay draws the seams again.


def _release():
    """Give back everything a running mode holds: the draw handlers, the timer,
    the status text and the cursor. Also run by unregister, since Blender drops
    a modal handler of a disabled add-on without calling its ``cancel``."""
    _remove_draw()
    modal, _live["modal"], _live["mode"] = _live["modal"], None, None
    if modal is not None:
        wm, timer, window, workspace = modal
        wm.event_timer_remove(timer)
        workspace.status_text_set(None)
        window.cursor_set("DEFAULT")
    _live["buttons"], _live["button_hover"] = [], None


# --------------------------------------------------------------------------
# Operator
# --------------------------------------------------------------------------

_PASS_TYPES = {
    "MIDDLEMOUSE", "TRACKPADPAN", "TRACKPADZOOM", "MOUSEROTATE", "MOUSESMARTZOOM",
    "NDOF_MOTION", "NDOF_BUTTON_MENU", "TIMER_REPORT", "WHEELUPMOUSE", "WHEELDOWNMOUSE",
}


def _window_region(area):
    for region in area.regions:
        if region.type == "WINDOW":
            return region
    return None


# [node] none: an interactive picking mode
# [feature] op:object.tailor_mode
class OBJECT_OT_TailorMode(Operator):
    bl_idname = "object.tailor_mode"
    bl_label = "Tailor Mode"
    bl_description = tip_(
        "Pick a run of edges on one piece and a run on another in the viewport, "
        "see the tie lines, press Enter to sew"
    )
    bl_options = {"REGISTER"}
    _installed = _over = False      # it takes events; its first read left nothing to do

    # [feature] prop:OBJECT_OT_TailorMode.find
    find: BoolProperty(  # pyright: ignore
        name="Find", default=False, options={"HIDDEN", "SKIP_SAVE"},
        description="Show the seams that Find Seams finds in the view",
    )

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D" and has_addon_data(context.scene)

    def invoke(self, context, event):
        session = _live["session"]
        # A second window can show another scene, which the mode's search
        # would pass over for its own.
        if session is not None and self.find and session.scene_uid == context.scene.session_uid:
            if not session.working:
                session.sync()
                # The report of a search that goes on is the running mode's.
                _live["mode"]._find(session)
            return {"FINISHED"}
        if _live["session"] is not None:
            # [feature] msg:OBJECT_OT_TailorMode.tailor_mode_is_already_running
            self.report({"INFO"}, iface_("Tailor mode is already running"))
            return {"CANCELLED"}
        if selection.mode(context) != "OBJECT":
            # [feature] msg:OBJECT_OT_TailorMode.tailor_mode_works_in_object_mode
            self.report({"ERROR"}, iface_("Tailor mode works in Object Mode"))
            return {"CANCELLED"}
        self._area = context.area
        self._region = _window_region(context.area)
        self._rv3d = context.area.spaces.active.region_3d
        self._session = TailorSession(context.scene, load=False)
        try:
            loading = self._work(self._session, "Tailor Mode",
                                 self._session.first_read_steps, self._loaded)
        except RuntimeError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if self._over:
            return {"CANCELLED"}
        # Before the run's own handler, which it hands every event to until that ends.
        self._install(context)
        if not loading:
            self._begin()
        return {"RUNNING_MODAL"}

    def _install(self, context):
        _install_draw(self._session, self._area)
        timer = attach_modal(self, context, 0.5)
        _live["modal"] = (
            context.window_manager, timer, context.window, context.workspace)
        _live["mode"] = self
        self._installed = True

    def _loaded(self, _result, error, outcome):
        """The first read has ended. Without pieces to sew, or stopped, the mode ends."""
        if self._installed and _live["session"] is not self._session:
            return                          # the mode was left meanwhile
        if error is not None:
            self.report({"ERROR"}, str(error))
        elif not outcome.canceled and not self._session.pieces:
            # [feature] msg:OBJECT_OT_TailorMode.no_shell_pieces_to_sew_put
            self.report({"ERROR"}, iface_("No Shell pieces to sew: put the cloth meshes in a Shell group"))
        self._over = error is not None or outcome.canceled or not self._session.pieces
        if self._installed and not self._over:
            self._begin()

    def _begin(self):
        self._header()
        # The step undo comes back to: the mode with nothing picked.
        self._step(self._session, "start")
        if self.find:
            self._find(self._session)
        self._area.tag_redraw()

    @staticmethod
    def _work(session, label, steps, done) -> bool:
        """Run ``steps(job)`` in slices, its progress in the status bar and Esc to stop it.
        The session takes nothing else meanwhile. ``done(result, error, outcome)`` ends it."""
        from ...mcp.tool_steps import start_steps

        def ended(result, error, outcome):
            session.working = False
            done(result, error, outcome)

        session.working = True
        try:
            return start_steps(label, lambda job, _seconds: steps(job), ended)
        except BaseException:
            session.working = False
            raise

    def _long(self, session, label, name, steps, wrote=False):
        """A long action of the mode, one undo step called *name* at its end, "" for none. A
        refusal is said in the view, and with *wrote* reported too."""
        def done(result, error, outcome):
            if outcome.stale:
                return
            written = wrote and (outcome.wrote or not outcome.canceled and error is None)
            if _live["session"] is not session:
                if written:
                    bpy.ops.ed.undo_push(message=f"Tailor: {name}")
                return
            if (error is not None or outcome.canceled) and (written or not name):
                # Those shown are of the scene before.
                session.suggestions, session.hover_suggestion = [], None
            if isinstance(error, ValueError):
                session.say(str(error), error=True)
                self.report({"ERROR"}, str(error))
            elif error is not None:
                self.report({"ERROR"}, iface_("Tailor mode: {reason}").format(reason=error))
            elif outcome.canceled:
                if written:                 # what it had sewn stays
                    session.sync()
                session.say(iface_("{operation} canceled.").format(operation=iface_(label)))
            elif wrote:
                self.report({"INFO"}, session.message)
            if name:
                self._step(session, name, wrote=written)
            self._header()
            self._area.tag_redraw()

        try:
            self._work(session, label, steps, done)
        except RuntimeError as exc:         # another run goes on
            session.say(str(exc), error=True)

    def _find(self, session):
        self._long(session, "Find Seams", "find", session.find_steps)

    def _sync(self, session):
        """``session.sync``, with the search it asks for in slices."""
        session.find_later = True
        try:
            session.sync()
        finally:
            session.find_later = False
        if session.to_find is not None and not running_label():
            self._long(session, "Find Seams", "", session.find_again_steps)

    @staticmethod
    def _step(session, name, wrote=False):
        """One undo step for an action that changed the picks, or with *wrote*
        the scene."""
        if session.store_picks() or wrote:
            bpy.ops.ed.undo_push(message=f"Tailor: {name}")

    def _header(self):
        bpy.context.workspace.status_text_set(iface_("Tailor: Enter sews, Esc leaves"))

    def _finish(self, context, area_alive=True):
        """Leave the mode. *area_alive* is False when the area is already gone."""
        _release()
        if area_alive:
            self._area.tag_redraw()

    def _inside(self, event):
        """Whether the pointer is over the 3D view itself: not over the
        sidebar, toolbar or header that lie on top of it, nor outside it."""
        def under(r):
            return (r.x <= event.mouse_x < r.x + r.width
                    and r.y <= event.mouse_y < r.y + r.height)

        return (
            self._region is not None
            and under(self._region)
            and not any(
                under(r) for r in self._area.regions
                if r.type != "WINDOW" and r.width > 1 and r.height > 1)
        )

    def _enters_ghosts(self, event):
        """Whether this is Enter for the ghosts of Find Seams with the pointer
        still on the sidebar, where the button that found them is."""
        area = self._area
        return (event.type in {"RET", "NUMPAD_ENTER"} and not event.ctrl
                and any(g["keep"] for g in self._session.suggestions)
                and area.x <= event.mouse_x < area.x + area.width
                and area.y <= event.mouse_y < area.y + area.height)

    def _left_behind(self, context):
        """Why the mode can no longer run here, as ``(area still shown,
        message)``, or None."""
        window = context.window
        if window is None or all(a != self._area for a in window.screen.areas):
            return False, iface_("Tailor mode ended: its 3D view is no longer shown")
        if self._area.type != "VIEW_3D":
            return True, iface_("Tailor mode ended: its 3D view is no longer shown")
        if context.scene.session_uid != self._session.scene_uid:
            return True, iface_("Tailor mode ended: the window shows another scene")
        if selection.mode(context) != "OBJECT":
            return True, iface_("Tailor mode ended: it works in Object Mode")
        return None

    def _mouse(self, event):
        return (event.mouse_x - self._region.x, event.mouse_y - self._region.y)

    def _view(self):
        return _View(self._region, self._rv3d)

    def modal(self, context, event):
        try:
            return self._modal(context, event)
        except ReferenceError:
            self._finish(context, area_alive=False)
            return {"CANCELLED"}
        except Exception as exc:
            self.report({"ERROR"}, iface_("Tailor mode: {reason}").format(reason=exc))
            self._finish(context)
            return {"CANCELLED"}

    def _write_step(self, name, change):
        """Run *change* on the scene and push its undo step; a refusal is said
        in the view and reported. True when it worked."""
        s = self._session
        try:
            done = change()
        except ValueError as exc:
            s.say(str(exc), error=True)
            self.report({"ERROR"}, str(exc))
            return False
        if done:
            self._step(s, name, wrote=True)
        return bool(done)

    def _bring(self, session):
        """Bring Together on the selected seam. Round a figure it takes seconds
        and runs in slices with its progress in the status bar; Esc ends it, and
        the mode goes on."""
        from ...core.stepped_op import Outcome, StepOwner, owned_by
        from ...mesh_ops import seam_ops

        item = session.selected()
        if item is None:
            session.say(iface_("Click a seam first"), error=True)
            return

        def not_brought(text):
            session.say(text, error=True)
            self.report({"ERROR"}, str(text))

        def done(outcome):
            if _live["session"] is not session or outcome.stale:
                return
            if outcome.canceled:
                session.say(iface_("Bring Together canceled; the pieces are where they were"))
            elif "done" in seam_ops.last_brought:
                session.sync()
                session.say(seam_ops.last_brought["done"]["said"])
                self._step(session, "bring pieces together", wrote=True)
            else:
                not_brought(seam_ops.last_brought.get("refused") or str(outcome.raised or outcome.error))
            self._header()
            self._area.tag_redraw()

        owner = StepOwner(done)
        seam_ops.last_brought.clear()
        try:
            with owned_by(owner):
                bpy.ops.object.tailor_bring_together(pair_index=item["pair"], seam_index=item["seam"])
        except RuntimeError as exc:
            not_brought(seam_ops.last_brought.get("refused") or str(exc))
            return
        if not owner.taken:
            done(Outcome(result={"FINISHED"}))

    def _act(self, action):
        """Run a toolbar action or its key. Returns True to leave the mode."""
        s = self._session
        if action == "leave":
            return True
        if action == "sew":
            if s.editing:
                s.clear()  # Enter ends the work on a seam.
            elif s.suggestions:
                self._long(s, "Sew", "sew", s.sew_kept_steps, wrote=True)
                return False
            elif self._write_step("sew", s.sew):
                self.report({"INFO"}, s.message)
        elif action not in s.tools() and action != "find":  # F always looks.
            if action in ("notch", "auto", "reverse", "ease", "pleat"):
                s.say(iface_("Pick two borders or click a seam first"), error=True)
            return False
        elif action == "bring":
            self._bring(s)
        elif action == "remove":
            self._write_step("remove seam", s.remove_seam)
        elif action == "fold":
            item = s.selected()
            self._write_step("fold", lambda: s.set_fold(s.committed.index(item), 0.0 if item["angle"] else 90.0))
        elif action == "reverse":
            s.toggle_reverse()
        elif action == "swap":
            s.swap()
        elif action == "ease":
            s.cycle_ease()
        elif action == "pleat":
            s.toggle_pleats()
        elif action == "notch":
            s.notch_mode = not s.notch_mode
            s.pending = {"A": None, "B": None}
            s.hover_nothing()
        elif action == "auto":
            s.auto_notch()
        elif action == "find":
            self._find(s)
            return False
        elif action == "clear":
            s.suggestions, s.hover_suggestion = [], None
            s.clear()
        self._write_step(action, s.store_selected)
        self._step(s, action)
        return False

    _KEYS = {
        "RET": "sew", "NUMPAD_ENTER": "sew", "SPACE": "sew", "R": "reverse",
        "S": "swap", "N": "notch", "BACK_SPACE": "clear",
        "K": "auto", "E": "ease", "P": "pleat", "D": "fold", "F": "find", "B": "bring",
    }

    def _drag(self, event):
        """The events while the arc of a fold is held."""
        s = self._session
        mouse = self._mouse(event)
        if event.type == "MOUSEMOVE":
            # A click trembles; it turns nothing before the pointer has left.
            if s.fold_drag[1] is not None or np.hypot(mouse[0] - s.mouse[0], mouse[1] - s.mouse[1]) > 4 * _scale():
                s.drag_fold(self._view(), mouse, fine=event.shift)
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self._write_step("fold", s.end_drag)
        elif event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            s.fold_drag = None
        self._area.tag_redraw()
        return {"RUNNING_MODAL"}

    def _modal(self, context, event):
        s = self._session
        if self._over:
            self._finish(context)
            return {"CANCELLED", "PASS_THROUGH"}
        left = self._left_behind(context)
        if left is not None:
            area_shown, message = left
            self.report({"INFO"}, message)
            self._finish(context, area_alive=area_shown)
            # The event is the user's: it was not meant for the mode.
            return {"CANCELLED", "PASS_THROUGH"}
        if s.working:
            return {"PASS_THROUGH"}  # to the run, which ends at Esc, an undo or its end
        if s.stale:
            # An undo or redo: the picks and seams are those of its step.
            self._sync(s)
            self._area.tag_redraw()
            if s.working:
                return {"PASS_THROUGH"}
        # A sidebar that opens, or a resize, moves the regions.
        self._region = _window_region(self._area)
        self._rv3d = self._area.spaces.active.region_3d
        if event.type == "TIMER":
            self._sync(s)
            self._area.tag_redraw()
            return {"PASS_THROUGH"}
        if event.type in _PASS_TYPES or event.type.startswith("NUMPAD_") and event.type != "NUMPAD_ENTER":
            return {"PASS_THROUGH"}
        if s.fold_drag is not None:
            return self._drag(event)
        if event.type == "ESC" and event.value == "PRESS":
            self._finish(context)
            return {"CANCELLED"}
        if event.type == "RIGHTMOUSE" and event.value == "PRESS" and self._inside(event):
            # Like a tool: the first right click drops the picks, the next leaves.
            if s.side_a is not None or s.side_b is not None or s.notch_mode or s.suggestions:
                s.suggestions, s.hover_suggestion = [], None
                s.clear()
                self._step(s, "clear")
                self._area.tag_redraw()
                return {"RUNNING_MODAL"}
            self._finish(context)
            return {"CANCELLED"}
        if event.type == "MOUSEMOVE":
            if not self._inside(event):
                return {"PASS_THROUGH"}
            x, y = self._mouse(event)
            s.mouse = (x, y)
            _live["button_hover"] = button_at(x, y)
            if _live["button_hover"] is not None:
                s.hover_nothing()
            else:
                s.hover_at(self._view(), (x, y), inner=event.alt)
            context.window.cursor_set(s.cursor(_live["button_hover"] is not None))
            self._area.tag_redraw()
            return {"PASS_THROUGH"}
        if event.type in {"LEFT_ALT", "RIGHT_ALT"} and s.mouse is not None and self._inside(event):
            # Alt turns the pick to the mesh lines before the pointer moves.
            s.hover_at(self._view(), s.mouse, inner=event.value == "PRESS")
            self._area.tag_redraw()
            return {"PASS_THROUGH"}
        # A click or a key elsewhere belongs to what is under the pointer.
        if event.value != "PRESS" or event.oskey or not (
                self._inside(event) or self._enters_ghosts(event)):
            return {"PASS_THROUGH"}
        # The panel, MCP or a script may have changed the seams or the meshes
        # since the last tick, and an action names them by position.
        s.sync()
        if event.ctrl:
            return {"PASS_THROUGH"}  # Undo and redo are Blender's own.
        if event.type == "LEFTMOUSE":
            x, y = self._mouse(event)
            action = button_at(x, y)
            if action is not None:
                if self._act(action):
                    self._finish(context)
                    return {"CANCELLED"}
                self._area.tag_redraw()
                return {"RUNNING_MODAL"}
            # Asked again here: the sync above may have changed the seams, and
            # a click can come without a move before it.
            s.hover_at(self._view(), (x, y), inner=event.alt)
            msg = ""
            if s.notch_mode:
                msg = s.click_notch(s.hover_notch)
            elif s.hover_suggestion is not None:
                s.toggle_ghost(s.hover_suggestion)
            elif s.hover_fold is not None:
                s.mouse = (x, y)
                s.fold_drag = (s.committed[s.hover_fold]["key"], None)
                self._area.tag_redraw()
                return {"RUNNING_MODAL"}
            elif s.hover_seam is not None:
                s.select_seam(s.hover_seam)
            elif s.hover is not None:
                msg = s.click_run(s.hover[:2], extend=event.shift)
            elif s.editing:
                s.clear()  # A click beside everything lets the seam go.
            if s.notch_mode:
                self._write_step("notch", s.store_selected)
            if msg:
                self.report({"WARNING"}, msg)
            self._step(s, "pick")
            self._area.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.type in {"X", "DEL"}:
            self._write_step("remove seam", s.remove_seam)
        elif event.type in self._KEYS:
            self._act(self._KEYS[event.type])
        else:
            return {"PASS_THROUGH"}
        self._area.tag_redraw()
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        self._finish(context)


classes = (OBJECT_OT_TailorMode,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    from .utils import unregister_classes

    # Ends a running modal first: Blender frees one of an unregistered class
    # without calling its cancel().
    unregister_classes(classes)
    _release()
