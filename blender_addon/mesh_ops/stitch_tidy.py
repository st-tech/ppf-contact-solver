# File: stitch_tidy.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Merge away the thin triangles a stitch line leaves where it cuts a mesh.
#
# A new vertex beside another vertex is merged with it. The merged vertex stands
# on the line, so an old vertex inside the cloth may slide onto the line, taking
# the values the new one had there. An old vertex is never deleted, so none is
# renumbered. Outlines, pins, folds and borders keep their shape.

import math
from statistics import median

import bmesh  # pyright: ignore

from ..core import stitch_lines

# A triangle whose smallest corner is under this angle is thin, or under this
# part of the usual smallest corner nearby where the mesh itself has thin ones.
_THIN = math.radians(15.0)
_USUAL = 0.6
# How far a vertex may move, in the mean length of the edges around it.
_MOVE = 0.55
# How far the line may leave its path where only that removes a thin triangle.
_KINK = 0.2
# How far a removed vertex may lie off the straight edge that replaces it: a
# line gives this much, an outline or a fold next to nothing.
_EXACT = 1e-3
_STRAIGHT = 0.12
# The most a line may turn at a vertex because of a merge, and how much a turn
# counts against the thin triangle it removes, per radian.
_TURN = math.radians(8.0)
_BEND = 4.0
# The least cosine between a new triangle and the surface that was there.
_LEVEL = 0.93
_PASSES = 8
# The kinds of vertex layers besides the vertex groups.
_VALUES = ("bool", "int", "float", "float_vector", "float_color", "color", "string", "shape")


def _smallest(a, b, c) -> float:
    """The smallest corner angle of a triangle, 0 for one of no area."""
    sides = sorted(((b - c).length, (c - a).length, (a - b).length))
    if sides[0] <= 0.0 or sides[1] <= 0.0:
        return 0.0
    cos = (sides[1] ** 2 + sides[2] ** 2 - sides[0] ** 2) / (2.0 * sides[1] * sides[2])
    return math.acos(max(-1.0, min(1.0, cos)))


def _area2(a, b, c) -> float:
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)


class Tidy:
    """Merges thin triangles around the vertices *added* to *bm*. *line* and
    *fold* are its edge layers, *pinned* tells a pinned vertex. *corners* are
    the vertices where a line was drawn to turn, whose places stay."""

    def __init__(self, bm, added, line, fold, pinned, corners=()):
        self.bm = bm
        # The new vertices, which may go, and all that a cut or a merge touched.
        self.added = {v for v in added if v.is_valid}
        self.touched = set(self.added)
        self.line, self.fold, self.pinned = line, fold, pinned
        self.corners = set(corners)
        self.uvs = list(bm.loops.layers.uv.values())

    def run(self):
        """Steps, one for each triangle mended."""
        self.limit = limit = self._limit()
        # A vertex that slides must take only triangles along.
        many = {f for v in self.added for e in v.link_edges
                for f in e.other_vert(v).link_faces if len(f.verts) > 3}
        if many:
            bmesh.ops.triangulate(self.bm, faces=list(many))
        for _ in range(_PASSES):
            faces = {f for v in self.touched if v.is_valid for f in v.link_faces}
            thin = sorted(([a, f.index, f] for f in faces if len(f.verts) == 3
                           for a in (self._angle(f),) if a < limit), key=lambda x: x[:2])
            self.rows = {row[2]: row for row in thin}
            done = False
            for row in thin:
                f = row[2]  # Read here: a weld puts the new triangle in place of the old.
                if f.is_valid and self._angle(f) < limit:
                    done = self._mend(f) or done
                    yield
            if not done:
                return

    def _limit(self) -> float:
        near = {f for v in self.added for e in v.link_edges
                for f in e.other_vert(v).link_faces
                if len(f.verts) == 3 and not self.added.intersection(f.verts)}
        return min(_THIN, _USUAL * median(map(self._angle, near))) if near else _THIN

    def _angle(self, face) -> float:
        return _smallest(*[v.co for v in face.verts])

    # -- what must keep its shape ---------------------------------------

    def _split_uv(self, edge) -> bool:
        first, second = edge.link_loops
        for layer in self.uvs:
            for loop in (first, first.link_loop_next):
                other = second if second.vert == loop.vert else second.link_loop_next
                if (loop[layer].uv - other[layer].uv).length > 1e-6:
                    return True
        return False

    def _border(self, edge) -> bool:
        """Whether *edge* is an outline, a fold, or a border of any kind."""
        if len(edge.link_faces) != 2 or edge.seam or not edge.smooth:
            return True
        first, second = edge.link_faces
        return bool((self.fold is not None and edge[self.fold])
                    or first.material_index != second.material_index or self._split_uv(edge))

    def _strong(self, vert) -> list:
        return [e for e in vert.link_edges if e[self.line] or self._border(e)]

    # -- one triangle ----------------------------------------------------

    def _mend(self, face) -> bool:
        best = None
        for edge in face.edges:
            for gone, stays in (edge.verts, reversed(edge.verts)):
                if gone not in self.added:
                    continue
                for slide in (False, True):
                    gain = self._merge_gain(edge, gone, stays, slide)
                    if gain is not None and (best is None or gain > best[0]):
                        best = (gain, self._merge, (edge, gone, stays, slide))
        for edge in face.edges:
            gain = self._flip_gain(edge)
            if gain is not None and (best is None or gain > best[0]):
                best = (gain, self._flip_diagonal, (edge,))
        if best is None:
            return False
        best[1](*best[2])
        return True

    def _merge_gain(self, edge, gone, stays, slide):
        """How much less thin the triangles around are with *gone* merged into
        *stays*, standing where *gone* was if *slide*. None when it may not."""
        around = [e for v in (gone, stays) for e in v.link_edges]
        size = sum(e.calc_length() for e in around) / len(around)
        length = edge.calc_length()
        strong = self._strong(gone)
        if slide:
            if self._strong(stays) or self.pinned(stays) or length > _MOVE * size:
                return None
        elif gone in self.corners:
            return None
        elif strong:
            if edge in strong:
                # Along its own line or border, where it is straight. A line
                # that ends or crosses there comes along a short way.
                border = self._border(edge)
                own = [e for e in strong if self._border(e) == border]
                if len(own) != len(strong) and (not border or length > _KINK * size):
                    return None
                if len(own) == 2 and own[0][self.line] == own[1][self.line]:
                    after = own[0] if own[1] == edge else own[1]
                    along = after.other_vert(gone).co - stays.co
                    if along.length_squared == 0.0:
                        return None
                    off = (gone.co - stays.co).cross(along).length / along.length
                    if off > (_EXACT if border else _STRAIGHT) * size:
                        return None
                elif len(own) != 1 or border or length > _KINK * size:
                    return None
            elif (any(self._border(e) for e in strong) or len(strong) != 2
                    or any(e[self.line] for e in stays.link_edges) or length > _KINK * size):
                return None
        elif self.pinned(gone) and not self.pinned(stays):
            return None
        # The surface stays one sheet: they share the corners of their triangles only.
        dying = set(edge.link_faces)
        ends = {e.other_vert(gone) for e in gone.link_edges} & {e.other_vert(stays) for e in stays.link_edges}
        moving = {f for v in ((gone, stays) if slide else (gone,)) for f in v.link_faces}
        if any(len(f.verts) != 3 for f in moving) or len(ends) != len(dying):
            return None
        for v in ends:
            one, two = self.bm.edges.get((gone, v)), self.bm.edges.get((stays, v))
            if (one[self.line] or self._border(one)) and (two[self.line] or self._border(two)):
                return None
        at = gone if slide else stays
        uvs = self._new_uvs(edge, stays if slide else gone, at)
        if uvs is None:
            return None
        # A thin triangle has no direction to go by, so each new one is held
        # against the whole surface around, and against what was as steep.
        surface = sum((f.normal * f.calc_area() for f in moving), gone.co * 0.0)
        if surface.length == 0.0:
            return None
        surface.normalize()
        level = min([_LEVEL] + [f.normal.dot(surface) for f in moving if self._angle(f) >= self.limit])
        before = sum(self._lack(self._angle(f)) for f in moving)
        after = 0.0
        for face in moving - dying:
            moved = [at.co if v in (gone, stays) else v.co for v in face.verts]
            normal = (moved[1] - moved[0]).cross(moved[2] - moved[0])
            if normal.length == 0.0 or normal.normalized().dot(surface) < level - 1e-6:
                return None
            for k, layer in enumerate(self.uvs):
                old = [l[layer].uv for l in face.loops]
                new = [uvs[l][k] if l in uvs else l[layer].uv for l in face.loops]
                if _area2(*old) * _area2(*new) < 0.0:
                    return None
            after += self._lack(_smallest(*moved))
        gain = self._gain(before, after)
        if gain is None or slide:
            return gain
        turn = self._turned(gone, stays)
        gain -= _BEND * turn
        return gain if turn <= _TURN and gain > 0.0 else None

    def _turned(self, gone, stays) -> float:
        """How much sharper the line gets anywhere when *gone* goes to *stays*."""
        before, after = 0.0, 0.0
        around = {e.other_vert(gone) for e in gone.link_edges if e[self.line]} | {gone, stays}
        for v in around:
            ends = [e.other_vert(v) for e in v.link_edges if e[self.line]]
            if len(ends) == 2:
                before = max(before, self._turn_at(ends[0].co, v.co, ends[1].co))
            if v is gone:
                continue
            ends = {stays if o is gone else o for o in ends}
            if v is stays:
                ends |= {e.other_vert(gone) for e in gone.link_edges if e[self.line]}
            ends = [o for o in ends if o is not v]
            if len(ends) == 2:
                after = max(after, self._turn_at(ends[0].co, v.co, ends[1].co))
        return max(0.0, after - before)

    @staticmethod
    def _turn_at(a, b, c) -> float:
        if a == b or b == c:
            return 0.0
        return (b - a).angle(c - b)

    def _lack(self, angle) -> float:
        """How thin a triangle with this smallest corner is: 0 when it is not."""
        return max(0.0, 1.0 - angle / self.limit) ** 2 + (0.0 if angle >= self.limit else 0.05)

    @staticmethod
    def _gain(before, after):
        return before - after if after < before - 1e-3 else None

    def _new_uvs(self, edge, moved, at):
        """``{corner: UVs}`` of vertex *moved* when it comes to *at* along
        *edge*. On each side of a UV border it takes what *at* has on that side.
        None when a side does not reach *at*."""
        out = {}
        for start in edge.link_faces:
            uv = next([l[layer].uv.copy() for layer in self.uvs] for l in start.loops if l.vert == at)
            faces, todo = set(), [start]
            while todo:
                face = todo.pop()
                if face in faces:
                    continue
                faces.add(face)
                for e in face.edges:
                    if moved in e.verts and len(e.link_faces) == 2 and not self._split_uv(e):
                        todo.extend(e.link_faces)
            for face in faces:
                corner = next(l for l in face.loops if l.vert == moved)
                if any((a - b).length > 1e-6 for a, b in zip(out.setdefault(corner, uv), uv)):
                    return None
        return out if len(out) == len(moved.link_loops) else None

    def _merge(self, edge, gone, stays, slide):
        moved, at = (stays, gone) if slide else (gone, stays)
        for loop, uv in self._new_uvs(edge, moved, at).items():
            for layer, there in zip(self.uvs, uv):
                loop[layer].uv = there
        if slide:
            self._take_values(gone, stays)
            stays.co = gone.co
        # Two edges become one, which stays what either of them was.
        kept = []
        for one in list(gone.link_edges):
            v = one.other_vert(gone)
            if v is stays:
                continue
            two = self.bm.edges.get((stays, v))
            both = [one] if two is None else [one, two]
            kept.append((v, max(e[self.line] for e in both),
                         0.0 if self.fold is None else max((e[self.fold] for e in both), key=abs),
                         any(e.seam for e in both), all(e.smooth for e in both)))
        self.added.discard(gone)
        if gone in self.corners:
            self.corners.remove(gone)
            self.corners.add(stays)
        self._weld(gone, stays)
        self.touched.add(stays)
        for v, line, fold, seam, smooth in kept:
            e = self.bm.edges.get((stays, v))
            e[self.line], e.seam, e.smooth = line, seam, smooth
            if self.fold is not None:
                e[self.fold] = fold
        for f in stays.link_faces:
            f.normal_update()

    def _weld(self, gone, stays):
        """What ``bmesh.ops.weld_verts`` does to the triangles around *gone*.
        Every operator of ``bmesh.ops`` walks the whole mesh, however little it changes."""
        bm = self.bm
        for edge in list(gone.link_edges):
            v = edge.other_vert(gone)
            if v is not stays and bm.edges.get((stays, v)) is None:
                bm.edges.new((stays, v), edge)
        for face in list(gone.link_faces):
            verts = [stays if v is gone else v for v in face.verts]
            row = self.rows.pop(face, None)
            if verts.count(stays) == 1 and bm.faces.get(verts) is None:
                made = bm.faces.new(verts, face)
                made.index = face.index
                for new, old in zip(made.loops, list(face.loops)):
                    new.copy_from(old)
                if row is not None and row[2].is_valid:
                    row[2] = made
                    self.rows[made] = row
        bm.verts.remove(gone)

    def _take_values(self, source, target):
        """Give *target* what the layers hold on *source*. ``copy_from`` would
        also take over the handle by which Python knows *source*."""
        layers = self.bm.verts.layers
        for kind in _VALUES:
            for name, layer in getattr(layers, kind).items():
                if name == stitch_lines.CUT:
                    continue
                value = source[layer]
                target[layer] = value.copy() if hasattr(value, "copy") else value
        for layer in layers.deform.values():
            target[layer].clear()
            for group, weight in source[layer].items():
                target[layer][group] = weight

    def _flip_gain(self, edge):
        """The same for turning *edge* to the other two corners."""
        if edge[self.line] or self._border(edge):
            return None
        first, second = edge.link_faces
        if len(first.verts) != 3 or len(second.verts) != 3:
            return None
        a, b = edge.verts
        c = next(v for v in first.verts if v not in (a, b))
        d = next(v for v in second.verts if v not in (a, b))
        if c is d or self.bm.edges.get((c, d)) is not None:
            return None
        size = edge.calc_length()
        normal = first.normal * first.calc_area() + second.normal * second.calc_area()
        if normal.length == 0.0:
            return None
        normal.normalize()
        for f in (first, second):
            if f.calc_area() > 1e-4 * size * size and f.normal.dot(normal) < _LEVEL:
                return None
        # Both halves on their own side: the four corners are convex.
        sides = [(d.co - c.co).cross(v.co - c.co) for v in (a, b)]
        if sides[0].dot(normal) * sides[1].dot(normal) >= 0.0:
            return None
        if any(s.length == 0.0 or abs(s.normalized().dot(normal)) < _LEVEL for s in sides):
            return None
        for layer in self.uvs:
            at = {l.vert: l[layer].uv for f in (first, second) for l in f.loops}
            if _area2(at[c], at[d], at[a]) * _area2(at[c], at[d], at[b]) >= 0.0:
                return None
        return self._gain(
            self._lack(self._angle(first)) + self._lack(self._angle(second)),
            self._lack(_smallest(a.co, c.co, d.co)) + self._lack(_smallest(b.co, c.co, d.co)))

    def _flip_diagonal(self, edge):
        turned = bmesh.utils.edge_rotate(edge, True)
        if turned is not None:
            for f in turned.link_faces:
                f.normal_update()
