# File: stitch_cut.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Make mesh edges run along a path drawn on a surface.
#
# Every new vertex comes from splitting an edge, so UV maps (the flat pattern
# among them), vertex groups and shape keys are interpolated by Blender, and no
# existing vertex is renumbered. The thin triangles a cut leaves are merged
# afterwards (``stitch_tidy``), which may slide a vertex inside the cloth onto
# the line. A pin counts every
# member of its group whatever the weight, so a new vertex joins one only
# between two pinned vertices. Fold lines and material borders are kept.

import bmesh  # pyright: ignore

from ..core import fold_lines, stitch_lines
from .stitch_tidy import Tidy
from mathutils.bvhtree import BVHTree  # pyright: ignore
from mathutils.geometry import closest_point_on_tri  # pyright: ignore

# A point nearer than this part of the face's mean edge to a vertex or an edge
# goes there, and a crossing nearer than this part of an edge to its end goes
# to that end.
_SNAP = 0.03
# A point farther than this from the surface is not on it, in mean edge lengths.
_REACH = 2.0
# A vertex within this part of an edge's length of the cutting plane is on it.
_ON_PLANE = 1e-4
# Two faces within this angle are one flat stretch, in radians.
_FLAT = 0.02
# A line turning more than this at a drawn point has a corner there, in radians.
_CORNER = 0.35
_SOURCE = "ppf_stitch_cut_face"


# Two points with the cloth turning far between them, as around a sleeve.
_FAR = "The cloth turns too far between these points: add a point between them"


class CutError(ValueError):
    """Why a path cannot be cut."""


class Cutter:
    """Cuts paths into *bm*; make one per bmesh, before any other change to it.
    *pins* are the numbers of the vertex groups that pins hold."""

    def __init__(self, bm, pins=()):
        self.bm = bm
        self.pins = tuple(pins)
        self.deform = bm.verts.layers.deform.active if self.pins else None
        ints = bm.verts.layers.int
        self.mark = ints.get(stitch_lines.CUT) or ints.new(stitch_lines.CUT)
        bm.faces.ensure_lookup_table()
        bm.normal_update()
        self.tree = BVHTree.FromBMesh(bm)
        # A face gets a number here when it is first split, and splitting hands
        # it to both parts: how the parts of an original face are found again.
        self.layer = bm.faces.layers.int.new(_SOURCE)
        self.fold = bm.edges.layers.float.get(fold_lines.ATTRIBUTE)
        self.original = list(bm.faces)
        self.added: list = []
        self.corners: set = set()  # Vertices where a line was drawn to turn.
        self.parts: dict[int, set] = {}

    def close(self, keep_layer):
        """Steps that triangulate what the cuts left with more corners, turn the diagonals
        around the cut for better shaped triangles, and drop the face layer.
        Edges with a value in *keep_layer*, a line's, are not turned."""
        many = {f for v in self.added for f in v.link_faces if len(f.verts) > 3}
        if many:
            bmesh.ops.triangulate(self.bm, faces=list(many))
        yield
        self._unflatten(keep_layer)
        self._improve(keep_layer)
        yield
        yield from Tidy(self.bm, self.added, keep_layer, self.fold, self._pinned, self.corners).run()
        self.bm.faces.layers.int.remove(self.bm.faces.layers.int[_SOURCE])
        self.bm.normal_update()

    def _unflatten(self, keep_layer):
        """Turn away the triangles of no area that triangulating a face with
        three corners on one straight side can leave."""
        faces = {f for v in self.added if v.is_valid for f in v.link_faces}
        for face in list(faces):
            if not face.is_valid or len(face.verts) != 3:
                continue
            longest = max(face.edges, key=lambda e: e.calc_length())
            flat = face.calc_area() <= _ON_PLANE * longest.calc_length() ** 2
            if flat and longest.is_manifold and not self._kept(longest, keep_layer):
                bmesh.utils.edge_rotate(longest, True)

    def _improve(self, keep_layer):
        """Flip the diagonals beside the new vertices toward even triangles.
        Only inside one flat stretch of the surface and of every UV map, where
        a flip changes neither the shape nor the pattern."""
        self.bm.normal_update()
        faces = {f for v in self.added if v.is_valid for f in v.link_faces}
        edges = [e for e in {e for f in faces for e in f.edges}
                 if e.is_manifold and not self._kept(e, keep_layer) and e.smooth and not e.seam
                 and all(len(f.verts) == 3 for f in e.link_faces)
                 and e.calc_face_angle(1.0) < _FLAT
                 and self._uv_joined(e)]
        if edges:
            faces = {f for e in edges for f in e.link_faces}
            bmesh.ops.beautify_fill(self.bm, faces=list(faces), edges=edges)

    def _pinned(self, vert) -> bool:
        return self.deform is not None and any(g in vert[self.deform] for g in self.pins)

    def _kept(self, edge, keep_layer) -> bool:
        """Whether *edge* is a stitch line, a fold line or a material border."""
        first, second = edge.link_faces
        return bool(edge[keep_layer] or (self.fold is not None and edge[self.fold])
                    or first.material_index != second.material_index)

    def _uv_joined(self, edge) -> bool:
        first, second = edge.link_loops
        for layer in self.bm.loops.layers.uv.values():
            for loop in (first, first.link_loop_next):
                other = second if second.vert == loop.vert else second.link_loop_next
                if (loop[layer].uv - other[layer].uv).length > 1e-6:
                    return False
        return True

    # -- primitives ----------------------------------------------------

    def _source(self, face) -> int:
        """The number of the original face that *face* is, or is a part of."""
        if not face[self.layer]:
            face[self.layer] = len(self.parts) + 1
            self.parts[face[self.layer]] = {face}
        return face[self.layer]

    def _parts_of(self, index) -> list:
        """What the cuts so far have made of original face *index*."""
        face = self.original[index]
        if not face.is_valid:
            raise CutError("The line could not be cut across a face")
        return [f for f in self.parts.get(face[self.layer], (face,)) if f.is_valid]

    def _face_split(self, face, a, b):
        source = self._source(face)
        new_face, _ = bmesh.utils.face_split(face, a, b)
        if new_face is None:
            raise CutError("The line could not be cut across a face")
        self.parts[source].add(new_face)

    def _triangulate(self, face, index):
        """What ``bmesh.ops.triangulate`` does to *face*, of original face *index*. That walks
        the whole mesh, so it is asked about a copy of the face alone."""
        verts, loops = list(face.verts), list(face.loops)
        alone = bmesh.new()
        try:
            alone.faces.new([alone.verts.new(v.co) for v in verts]).normal_update()
            alone.verts.index_update()
            bmesh.ops.triangulate(alone, faces=list(alone.faces))
            made = [[v.index for v in f.verts] for f in alone.faces]
        finally:
            alone.free()
        parts = []
        for corners in made:
            part = self.bm.faces.new([verts[k] for k in corners], face)
            for new, k in zip(part.loops, corners):
                new.copy_from(loops[k])
            part.normal_update()
            parts.append(part)
        self.parts[self._source(face)].update(parts)
        if self.original[index] == face:
            self.original[index] = parts[0]
        self.bm.faces.remove(face)

    def _connect(self, a, b):
        """The edge from *a* to *b*, splitting a face they share; None when they share none."""
        edge = self.bm.edges.get((a, b))
        if edge is None:
            for face in a.link_faces:
                if b in face.verts:
                    self._face_split(face, a, b)
                    edge = self.bm.edges.get((a, b))
                    break
        return edge

    def _split_edge(self, edge, start, fac):
        free = () if self.deform is None else [
            g for g in self.pins if not all(g in v[self.deform] for v in edge.verts)]
        _, vert = bmesh.utils.edge_split(edge, start, fac)
        for g in free:
            if g in vert[self.deform]:
                del vert[self.deform][g]
        vert[self.mark] = 1
        self.added.append(vert)
        return vert

    # -- a point -------------------------------------------------------

    def point(self, co):
        """A vertex at *co* (mesh coordinates) on the surface."""
        location, _, index, _ = self.tree.find_nearest(co)
        if location is None:
            raise CutError("The mesh has no face to draw on")
        best = None
        for face in self._parts_of(index):
            verts = [v.co for v in face.verts]
            for k in range(1, len(verts) - 1):
                near = closest_point_on_tri(location, verts[0], verts[k], verts[k + 1])
                away = (near - location).length
                if best is None or away < best[0]:
                    best = (away, face, near)
        _, face, p = best
        # A face of four or more corners is split first: its diagonals are
        # edges the point may lie on.
        if len(face.verts) > 3:
            source = self._source(face)
            self._triangulate(face, index)
            face = min(
                (f for f in self.parts[source] if f.is_valid and len(f.verts) == 3),
                key=lambda f: (closest_point_on_tri(p, *[v.co for v in f.verts]) - p).length,
            )
        size = sum(e.calc_length() for e in face.edges) / len(face.edges)
        if (co - location).length > _REACH * size:
            raise CutError("A point of the line is not on the surface")
        radius = _SNAP * size
        vert = min(face.verts, key=lambda v: (v.co - p).length)
        if (vert.co - p).length <= radius:
            return vert
        for edge in face.edges:
            a, b = edge.verts
            along = b.co - a.co
            t = max(0.0, min(1.0, (p - a.co).dot(along) / along.length_squared))
            if (a.co + along * t - p).length <= radius:
                new = self._split_edge(edge, a, t)
                self._even_out(new)
                return new
        return self._inside(face, p)

    def _even_out(self, vert):
        """Triangulate the faces a split edge left with four corners."""
        for face in list(vert.link_faces):
            if len(face.verts) == 4:
                corners = list(face.verts)
                other = corners[(corners.index(vert) + 2) % 4]
                self._face_split(face, vert, other)

    def _inside(self, face, p):
        """A vertex at *p* inside *face*: a line from one corner through *p* to
        the far side, split there."""
        corners = list(face.verts)
        best = None
        for i, apex in enumerate(corners):
            a, b = corners[(i + 1) % 3], corners[(i + 2) % 3]
            ray, side = p - apex.co, b.co - a.co
            normal = ray.cross(side)
            if normal.length_squared == 0.0:
                continue
            # Where the ray from the apex through p meets the far side.
            t = (a.co - apex.co).cross(ray).dot(normal) / normal.length_squared
            if 0.0 < t < 1.0 and (best is None or abs(t - 0.5) < abs(best[0] - 0.5)):
                best = (t, apex, a, b)
        if best is None:
            raise CutError("The line could not be placed inside a face")
        t, apex, a, b = best
        foot = self._split_edge(self.bm.edges.get((a, b)), a, t)
        self._even_out(foot)
        edge = self._connect(apex, foot)
        fac = (p - apex.co).length / (foot.co - apex.co).length
        vert = self._split_edge(edge, apex, fac)
        self._even_out(vert)
        return vert

    # -- a segment -----------------------------------------------------

    def path(self, start, end):
        """The vertices from *start* to *end* over the surface, cutting faces on
        the way. Yields after each cut."""
        chain = [start]
        v = start
        for _ in range(4 * len(self.bm.faces) + 16):
            if v == end:
                return chain
            if self._connect(v, end) is not None:
                return chain + [end]
            v = self._step(v, end)
            chain.append(v)
            yield
        raise CutError(_FAR)

    def _step(self, v, end):
        """The next vertex from *v* toward *end*, in the plane through both that
        stands on the surface."""
        toward = end.co - v.co
        up = sum((f.normal for f in v.link_faces), toward * 0.0)
        side = toward.cross(up)
        if side.length == 0.0:
            raise CutError(_FAR)
        side.normalize()
        best = None
        for face in v.link_faces:
            for edge in face.edges:
                if v in edge.verts:
                    continue
                a, b = edge.verts
                flat = _ON_PLANE * edge.calc_length()
                sa, sb = (a.co - v.co).dot(side), (b.co - v.co).dot(side)
                sa = 0.0 if abs(sa) <= flat else sa
                sb = 0.0 if abs(sb) <= flat else sb
                if sa * sb > 0.0:
                    continue
                # An edge lying on the plane is met at both of its ends.
                for t in ((0.0, 1.0) if sa == sb else (sa / (sa - sb),)):
                    step = a.co.lerp(b.co, t) - v.co
                    score = step.normalized().dot(toward.normalized())
                    if score > 0.0 and (best is None or score > best[0]):
                        best = (score, face, edge, a, b, t)
        if best is None:
            raise CutError(
                "The line leaves the surface: draw it across the cloth, "
                "with a point on each side of a hole or a sharp fold"
            )
        _, face, edge, a, b, t = best
        here = (end.co - v.co).length
        near = a if t < _SNAP else b if t > 1.0 - _SNAP else None
        if near is not None and ((end.co - near.co).length < here or t in (0.0, 1.0)):
            vert = near
        else:
            vert = self._split_edge(edge, a, t)
        if self._connect(v, vert) is None:
            raise CutError("The line could not be cut across a face")
        self._even_out(vert)
        return vert


def cut(bm, paths, line_layer, line_id, pins=()):
    """Steps that make edges of *bm* run through each of *paths*, ``[(points, closed), ...]``
    in mesh coordinates, and give them *line_id*. Returns how many edges the
    line has. *pins*: see :class:`Cutter`."""
    cutter = Cutter(bm, pins)
    for points, closed in paths:
        verts, numbers = [], []
        for k, co in enumerate(points):
            yield
            vert = cutter.point(co)
            if not verts or verts[-1] != vert:
                verts.append(vert)
                numbers.append(k + 1)
        if closed and len(verts) > 2 and verts[0] != verts[-1]:
            verts.append(verts[0])
            numbers.append(1)
        if len(verts) < 2:
            raise CutError("The points of the line all fall on one vertex; draw a longer line")
        turns = zip(verts, verts[1:], verts[2:] + (verts[1:2] if verts[0] == verts[-1] else []))
        cutter.corners.update(b for a, b, c in turns if a != b != c and (b.co - a.co).angle(c.co - b.co, 0.0) > _CORNER)
        for k, (start, end) in enumerate(zip(verts, verts[1:])):
            try:
                chain = yield from cutter.path(start, end)
            except CutError as exc:
                raise CutError(f"{exc} (points {numbers[k]} and {numbers[k + 1]})") from None
            for a, b in zip(chain, chain[1:]):
                edge = bm.edges.get((a, b))
                edge[line_layer] = line_id
    yield from cutter.close(line_layer)
    return sum(1 for e in bm.edges if e[line_layer] == line_id)
