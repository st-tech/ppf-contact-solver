# File: arrange.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Flat, sewn pieces of a garment brought from rough places round a figure to a
# start the solver accepts: every triangle at the size it was cut, the two edges
# of a seam a needle's width apart, nothing in the figure, and pieces that lie on
# each other apart, in their order.
#
# The pieces move together, by many small rounds. Each round corrects in turn
#
#   * the size: every triangle toward the nearest one that is hardly strained,
#   * the evenness: a vertex along the normal toward its neighbors, as far out of
#     their middle as it is in the pressed shape (none: flat),
#   * the seams: the two ends of a tie to their distance, on their own sides,
#   * the layers: a point over another piece out of it, on the side its layer says,
#   * the figure: a point out of it by the clearance.
#
# What still crosses after that is a small patch of cloth on the wrong side of
# another: it is sent back, and what is over its size then gives way, in turns,
# until neither is left or the turns are used up. The report says what is left.
#
# There is no clock and no random number in here, so the same input gives the
# same result. numpy only, no Blender: the caller hands in the figure as a
# function that finds the nearest points on it.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# A rest triangle thinner than this (smallest over largest singular value) has no
# size to go back to.
_THIN = 0.01
# Cosines of the angle across an edge below which it is a fold: in a pressed shape,
# in a start that comes without one, and where the outer face of the cloth turns.
_FOLD, _LAID, _TURN = 0.85, -0.3, 0.3
# How far from its cut size a triangle of a fold that is kept may be.
_TRUE = 0.15
# And over this it is no fold however straight.
_ROUGH = 0.7
# And how far from its seams, over its size, a piece that lies as it shall may be.
_NEAR = 0.1
# Cloth under this share of its cut length is pressed short.
_SHORT = 0.97
# Transfer refuses an edge under half its cut length.
_CRUMPLED = 0.55
# Ease In takes no triangle stretched by half.
_TORN = 1.45
# The share of the points of a piece near another that must be on one side of it for the
# whole to be, and how many there must be to tell; how far cloth may dip past the rim of held cloth, by the way past it.
_ONE_SIDE = 0.98
_NEAR_BY = 3
_DIP = 0.2
_REFUSED = 0.1
# From this share of long triangles on, the cloth is tight, not only here and there.
_TIGHT = 0.03
# The stretch over its cut that a start may keep, however much the cloth may take.
_AIM = 0.05
# A piece with triangles this much longer than cut is too small.
_LONG = 1.1
# The bend between two triangles, in radians, that smooth cloth may have, and what one
# more counts against as much stretch.
_SMOOTH = 0.15
_DENT = 0.05
# Layers that end too close are moved apart to a little more than the solver asks for,
# in so many rounds between two looks, and so many looks.
_ROOM = 1.1
_ROOM_ROUNDS = 30
_ROOM_LOOKS = 6
# Welded vertices so near each other, over the length of an edge, are held in one place.
_MET = 0.5
# Over so many edges round a place that has to go back the rest is joined to it.
_MIXED = (4, 8, 16)
# What one triangle that cannot start, or one sharp bend, counts against stretch.
_HARD = 5.0
# Over so many edges round a torn triangle the cloth is moved by itself at the end.
_SPOT = 16
# And for so many turns nothing there keeps off the rest, or, where it still crosses
# after them, until it is clean once, up to so many.
_UNDONE = 4
_UNDONE_MOST = 16
# How stiff a stitch is against a triangle, where both are solved together.
_STITCH = 8.0
# And a contact.
_WALL = 8.0
# How much a vertex would rather stay than follow cloth far off.
_LOOSE = 0.002
# The fewest edges in a row that make a fold.
_LINE = 5


@dataclass
class Piece:
    """One cut piece. Positions are in the world, lengths in meters."""

    name: str
    points: np.ndarray          # (n, 3), where it is
    tri: np.ndarray             # (t, 3)
    rest: np.ndarray            # (n, 3), as it was cut
    offset: float = 0.0         # the solver's contact offset
    gap: float = 0.001          # the solver's contact gap
    limit: float = 0.05         # how far a triangle may be over its cut size
    accept: float = 0.05        # how far the solver takes it over that at the start
    held: np.ndarray | None = None      # (n,) bool: vertices that stay (pins)
    pressed: np.ndarray | None = None   # (n, 3): the shape it was pressed into
    sound: bool = False         # the start check finds nothing wrong with it
    asked: bool = False         # called by its name: it is to be brought to its seams


@dataclass
class Ties:
    """The stitches of all seams, over the vertices of all pieces in a row:
    vertex ``source[k]`` to the point ``sum(weight[k] * corners[k])``, *keep*
    apart. Vertices with the same number in *welded* are one to the solver."""

    source: np.ndarray
    corners: np.ndarray
    weight: np.ndarray
    keep: np.ndarray
    welded: np.ndarray | None = None


@dataclass
class Settings:
    clearance: float = 0.0035
    rounds: int = 900
    even: float = 0.3
    fold: float = 0.3
    # How short the cloth may be pressed: hardly, or a hem climbs. It may give way more
    # while the pieces find their places and near what crosses, and comes back once
    # nothing does.
    short: float = 0.99
    give: float = 0.85
    give_later: float = 0.93
    # Each round goes on with this much of the way of the one before.
    momentum: float = 0.8
    # The same in the turns for the size, which only slide the cloth along.
    size_momentum: float = 0.98
    # Rounds between two looks at what is near.
    look: int = 20
    # Rounds between two looks for triangles that cross the figure, whose vertices
    # then stand farther off it.
    check: int = 60
    # Turns in which all of the cloth moves: it ends when so many have brought nothing
    # better, or so many no fewer crossings, and at the latest after so many.
    repairs: int = 40
    idle: int = 6
    most_repairs: int = 200
    # How often that and the places take turns, and how many turns the places get.
    cycles: int = 4
    most_places: int = 40
    # A place: so many edges round what crosses, twice as many with every second try
    # that brought nothing. So many tries, each of so many turns.
    near: int = 3
    tries: int = 6
    repair_turns: int = 6
    repair_rounds: int = 20
    repair_even: float = 0.15
    # A turn for the size evens out first, and ends on the size alone.
    size_even: float = 0.05
    lift: float = 0.001
    # How much of the way back to its place a piece that starts as it shall goes each round.
    stay: float = 0.01
    # Rounds that even out a start that is clean.
    settle: int = 60
    # Turns that take the last long spots out of cloth that fits.
    polish: int = 100
    # How far off its distance a seam may stay in these, as a share of it.
    slack: float = 0.2
    # How much of the dents a few cells wide each round of them takes out.
    fair: float = 0.02
    # Over how many edges the size is shared out in one of them.
    far: int = 20
    # How much a piece that lay as it shall stays where it is in these.
    hold: float = 0.05
    # How far cloth may climb the figure in these, to where it would fit.
    climb: float = 0.01
    # Of these, how many may bring next to nothing.
    stuck: int = 8
    # So many turns in a row may what they brought across take to go back.
    across: int = 4


@dataclass
class Report:
    rounds: int = 0
    large: np.ndarray | None = None     # triangles far over their size, by piece
    longest: np.ndarray | None = None   # the largest strain, by piece
    spots: list | None = None           # where it is stretched most, by piece: strain, vertex
    repairs: int = 0
    crossing: int = 0
    stretch: float = 0.0
    # The largest strain over a piece's limit; 0 or less: none.
    over: float = 0.0
    # What still crosses: vertices at the figure, and pairs of cloth triangles.
    inside: np.ndarray | None = None
    pairs: np.ndarray | None = None
    # Whether every piece lay as it shall before anything moved.
    sound: bool = False
    # The pairs that crossed before anything moved.
    tangled: np.ndarray | None = None


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1), 1e-12)[:, None]


class _Cloth:
    """All pieces as one set of points, with what is measured once."""

    def __init__(self, pieces, ties):
        counts = [len(p.points) for p in pieces]
        self.base = np.concatenate([[0], np.cumsum(counts)])
        self.count = n = int(self.base[-1])
        self.tri = np.concatenate([p.tri + b for p, b in zip(pieces, self.base)]).astype(np.int64)
        self.piece = np.repeat(np.arange(len(pieces)), counts)
        self.owner = self.piece[self.tri[:, 0]]
        self.rest = np.concatenate([p.rest for p in pieces]).astype(np.float64)
        self.offset = np.array([p.offset for p in pieces])
        self.sound, self.asked = (np.array([getattr(p, k) for p in pieces], dtype=bool) for k in ("sound", "asked"))
        self.gap = np.array([p.gap for p in pieces])
        self.held = np.concatenate([
            np.zeros(c, bool) if p.held is None else np.asarray(p.held, bool)
            for p, c in zip(pieces, counts)])
        self.free = np.where(self.held, 0.0, 1.0)
        self.ties = ties
        self.welded = np.arange(n) if ties.welded is None else np.asarray(ties.welded, dtype=np.int64)
        self.sewn = np.zeros(n, bool)
        self.sewn[ties.source] = True
        self.sewn[ties.corners[ties.weight > 1e-6]] = True
        self.accept, self.limit = (np.array([getattr(q, k) for q in pieces]) for k in ("accept", "limit"))
        self.measure(self.tri)
        # Edges, the border of the cloth and the middle of the neighbors.
        pair = np.sort(np.concatenate([self.tri[:, [0, 1]], self.tri[:, [1, 2]], self.tri[:, [2, 0]]]), axis=1)
        self.edges, used = np.unique(pair, axis=0, return_counts=True)
        self.edge = float(np.mean(np.linalg.norm(
            self.rest[self.edges[:, 0]] - self.rest[self.edges[:, 1]], axis=1)))
        self.border = np.zeros(n, bool)
        self.border[self.edges[used == 1].ravel()] = True
        both = np.concatenate([self.edges, self.edges[:, ::-1]])
        # A border vertex is evened along the border alone, or it would shrink.
        rim = np.zeros(n, bool)
        rim[self.edges[used == 1].ravel()] = True
        on = np.concatenate([used == 1, used == 1])
        keep = ~rim[both[:, 0]] | on
        self.near_a, self.near_b = both[keep].T
        self.valence = np.maximum(np.bincount(self.near_a, minlength=n), 1)[:, None]
        self.all_a, self.all_b = both.T
        self.degree = np.maximum(np.bincount(self.all_a, minlength=n), 1)[:, None]
        # Pairs of triangles with a common edge, and the two corners off that edge.
        side = np.sort(np.stack([self.tri[:, [0, 1]], self.tri[:, [1, 2]], self.tri[:, [2, 0]]]), axis=2)
        side = side.reshape(-1, 2)
        order = np.lexsort((side[:, 1], side[:, 0]))
        same = np.flatnonzero((side[order[1:]] == side[order[:-1]]).all(axis=1))
        one, two = order[same], order[same + 1]
        count = len(self.tri)
        self.beside = np.stack([one % count, two % count], axis=1)
        opposite = np.concatenate([self.tri[:, 2], self.tri[:, 0], self.tri[:, 1]])
        self.wings = np.stack([opposite[one], opposite[two]], axis=1)
        hinge = side[one]
        # The folds to keep: those of the shape a piece was pressed into, and where
        # none is given, those it is laid in at the start. Elsewhere the cloth is
        # evened out, to the bulge the pressed shape has.
        start = np.concatenate([p.points for p in pieces]).astype(np.float64)
        shape = np.concatenate([p.points if p.pressed is None else p.pressed for p in pieces]).astype(np.float64)
        shown = np.concatenate([np.full(c, p.pressed is not None) for p, c in zip(pieces, counts)])
        self.bend = self._bend(start)
        bend = self._bend(shape)
        folded = bend < np.where(shown[self.wings[:, 0]], _FOLD, _LAID)
        # Cloth that starts out of size is crumpled there, not folded.
        crumpled = np.zeros(count, bool)
        size = np.abs(self.strain(shape) - 1.0).max(axis=1)
        crumpled[np.flatnonzero(self.solid)] = size > _TRUE
        # But a pleat that runs straight in the cut is one, though roughly laid.
        torn = np.zeros(count, bool)
        torn[np.flatnonzero(self.solid)] = size > _ROUGH
        straight = folded & ~torn[self.beside].any(axis=1)
        straight[straight] = _straight(self.rest, hinge[straight])
        folded &= ~crumpled[self.beside].any(axis=1) | straight
        # And a fold is a line: a pinch at the point of a dart is let go.
        line = _parts(hinge[folded], n)
        folded[folded] = np.bincount(line[hinge[folded][:, 0]], minlength=n)[line[hinge[folded][:, 0]]] >= _LINE
        self.fold = self.wings[folded]
        # Every other edge is to lie smooth.
        self.open, self.hinge = ~folded, hinge
        self.fold_wide = np.linalg.norm(shape[self.fold[:, 0]] - shape[self.fold[:, 1]], axis=1)
        self.smooth = np.ones(n)
        self.smooth[hinge[folded].ravel()] = 0.0
        self.smooth[self.fold.ravel()] = 0.0
        # Where a pressed vertex lies from the middle of its neighbors, in its own
        # frame: the normal, the way to one neighbor, and across.
        self.shown = shown
        self.beacon = np.arange(n)
        self.beacon[self.all_a[::-1]] = self.all_b[::-1]
        off = self.middle(shape) - shape
        self.own = np.where(shown[:, None], np.stack([_dot(off, axis) for axis in self.frame(shape)], axis=1), 0.0)

    def join(self, p, far=False):
        """Welded vertices in one place: where one is held, else in their middle. Those
        that are not near each other yet are left to their stitches, unless *far*."""
        if self.ties.welded is None:
            return p
        fixed = np.bincount(self.welded, self.held, self.count) > 0
        share = np.where(fixed[self.welded], self.held, 1.0)
        many = np.maximum(np.bincount(self.welded, share, self.count), 1.0)[:, None]
        one = (self.add(self.welded, share[:, None] * p) / many)[self.welded]
        if far:
            return one
        off = np.linalg.norm(one - p, axis=1) > _MET * self.edge
        return np.where((np.bincount(self.welded, off, self.count) > 0)[self.welded, None], p, one)

    def dents(self, p):
        """How far each vertex is off the cloth in a dent or a bump a few cells wide,
        and the way. The shape at large has none: it does not flatten for it."""
        off = self.uneven(p)
        normal = self.normals(p)
        return _dot(off - self.middle(off), normal)[:, None], normal

    def frame(self, p):
        normal = self.normals(p)
        d = p[self.beacon] - p
        along = _unit(d - _dot(d, normal)[:, None] * normal)
        return normal, along, np.cross(normal, along)

    def uneven(self, p):
        """The way of each vertex to where it lies evenly among its neighbors, or
        as it was pressed."""
        off = self.middle(p) - p
        if self.shown.any():
            for k, axis in enumerate(self.frame(p)):
                off -= self.own[:, k, None] * axis
        return off

    def _bend(self, p):
        """The cosine of the angle across each inner edge: 1 flat, -1 folded over."""
        a, b, c = (p[self.tri[:, k]] for k in range(3))
        normal = _unit(np.cross(b - a, c - a))
        return _dot(normal[self.beside[:, 0]], normal[self.beside[:, 1]])

    def creases(self, p, angle):
        """The inner edges, folds aside, across which the cosine is under *angle*:
        their two ends and the two corners off them."""
        sharp = self.open & (self._bend(p) < angle)
        return np.concatenate([self.hinge[sharp], self.wings[sharp]], axis=1)

    def dented(self, p):
        """By how much the cloth bends more than a smooth one does, folds aside, summed
        over its edges."""
        angle = np.arccos(np.clip(self._bend(p)[self.open], -1.0, 1.0))
        return float(np.maximum(angle - _SMOOTH, 0.0).sum())

    def unfold(self, p, creases):
        """Creased edges opened: the two corners off each go apart, toward as far as
        they are in flat cloth. Evening cannot open one at the border."""
        a, b, c, d = creases.T
        long = np.maximum(np.linalg.norm(self.rest[b] - self.rest[a], axis=1), 1e-12)
        along, high = [], []
        for k in (c, d):
            way = self.rest[k] - self.rest[a]
            s = _dot(way, self.rest[b] - self.rest[a]) / long
            along.append(s)
            high.append(np.sqrt(np.maximum(_dot(way, way) - s ** 2, 0.0)))
        wide = np.sqrt((along[0] - along[1]) ** 2 + (high[0] + high[1]) ** 2)
        way = p[d] - p[c]
        now = np.linalg.norm(way, axis=1)
        pull = (0.25 * np.maximum(0.8 * wide - now, 0.0) / np.maximum(now, 1e-9))[:, None] * way
        index = np.concatenate([c, d])
        many = np.maximum(np.bincount(index, minlength=self.count), 1)[:, None]
        return self.add(index, np.concatenate([-pull, pull])) / many

    def keep_folds(self, p, share):
        """The two sides of a fold toward the distance they were pressed to."""
        d = p[self.fold[:, 1]] - p[self.fold[:, 0]]
        size = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        pull = (0.5 * share * (size - self.fold_wide) / size)[:, None] * d
        index = self.fold.T.ravel()
        count = np.maximum(np.bincount(index, minlength=self.count), 1)[:, None]
        return self.add(index, np.concatenate([pull, -pull])) / count

    def measure(self, tri):
        """Measure the strain on *tri*, the triangles as bent cloth is split,
        slivers aside."""
        a, b, c = (self.rest[tri[:, k]] for k in range(3))
        u, v = b - a, c - a
        long = np.linalg.norm(u, axis=1)
        along = _dot(u, v) / np.maximum(long, 1e-12)
        high = np.sqrt(np.maximum(_dot(v, v) - along ** 2, 0.0))
        size = np.linalg.svd(np.stack([
            np.stack([long, along], 1), np.stack([np.zeros_like(long), high], 1)], 1), compute_uv=False)
        s = self.solid = (size[:, 0] > 0) & (size[:, 1] >= _THIN * np.maximum(size[:, 0], 1e-12))
        self.cut = tri[s]
        # Each in its own plane.
        self.ux, self.vx, self.vy = long[s], along[s], high[s]
        # Without Ease In the aim is the measure here too, or a loose limit would let it stop.
        aim = np.where(self.accept > self.limit, self.accept, np.minimum(self.limit, _AIM))
        self.taken = 1.0 + aim[self.owner[s]]
        # What it may stretch as it moves is no aim for the start.
        self.most = 1.0 + 0.9 * np.minimum(self.limit, _AIM)[self.owner[s]]
        self.flat_index = self.cut.T.ravel()
        self.table = None
        self.around = np.maximum(np.bincount(self.flat_index, minlength=self.count), 1)[:, None]

    def _table(self):
        """The vertices each one shares a triangle with, a row for each, filled up with
        itself, and the place in it of each side of a triangle, there and back."""
        one, two = self.cut.T.ravel(), self.cut[:, [1, 2, 0]].T.ravel()
        one, two = np.concatenate([one, two]), np.concatenate([two, one])
        pairs, back = np.unique(one * self.count + two, return_inverse=True)
        row = pairs // self.count
        many = np.bincount(row, minlength=self.count)
        at = np.arange(len(pairs)) - (np.cumsum(many) - many)[row]
        near = np.repeat(np.arange(self.count)[:, None], max(int(many.max(initial=0)), 1), axis=1)
        near[row, at] = pairs % self.count
        return near, (row * near.shape[1] + at)[back.ravel()]

    def strain(self, p):
        """The largest and the smallest strain of each cut triangle, 1 at rest."""
        a, b, c = (p[self.cut[:, k]] for k in range(3))
        u = (b - a) / self.ux[:, None]
        v = ((c - a) - self.vx[:, None] * u) / self.vy[:, None]
        uu, uv, vv = _dot(u, u), _dot(u, v), _dot(v, v)
        mean, r = 0.5 * (uu + vv), np.sqrt(0.25 * (uu - vv) ** 2 + uv * uv)
        return np.sqrt(np.maximum(np.stack([mean + r, mean - r], axis=1), 0.0))

    def large(self, p):
        """How many triangles of each piece are far longer than cut, but for those at
        a seam, which are drawn to the other side; and the most any is, of all."""
        long = self.strain(p)[:, 0]
        over = (long > np.maximum(self.most, _LONG)) & ~self.sewn[self.cut].any(axis=1)
        most = np.ones(len(self.base) - 1)
        np.maximum.at(most, self.piece[self.cut[:, 0]], long)
        return np.bincount(self.piece[self.cut[over, 0]], minlength=len(self.base) - 1), most

    def spots(self, p):
        """Where each piece is stretched the most, over a patch of a few edges, and by
        how much there: ``(strain, vertex)`` of each piece."""
        many = np.maximum(np.bincount(self.flat_index, minlength=self.count), 1)
        long = np.tile(self.strain(p)[:, 0], 3)
        at = np.bincount(self.flat_index, long, self.count) / many
        at[np.bincount(self.flat_index, minlength=self.count) == 0] = 1.0
        for _ in range(4):
            at = 0.5 * (at + np.bincount(self.all_a, at[self.all_b], self.count) / self.degree[:, 0])
        first = [a + int(at[a:b].argmax()) for a, b in zip(self.base[:-1], self.base[1:])]
        return [(float(at[k]), k) for k in first]

    def excess(self, p):
        """How many triangles nothing lets start, or hard creases, there are; and by
        how much all that are over their limit, or pressed short, are. One the solver
        would refuse as it is set counts as much as a tenth of its size more."""
        long, wide = self.strain(p).T
        refused = _REFUSED * (long > self.taken).sum()
        return int(self.torn(p).sum()) + len(self.creases(p, 0.0)), float(
            np.maximum(long - self.most, 0.0).sum() + np.maximum(_SHORT - wide, 0.0).sum() + refused)

    def torn(self, p):
        """The triangles no solve starts from."""
        long, wide = self.strain(p).T
        return (long > _TORN) | (wide < _CRUMPLED)

    def can_start(self, p):
        return not self.torn(p).any()

    def over_size(self, p, accepted=False):
        """How far the triangle most over its limit, or over what the solver
        accepts, is over it, or a crumpled one short of its size; 0 or less: none."""
        long, wide = self.strain(p).T
        return float(np.maximum(long - (self.taken if accepted else self.most), _CRUMPLED - wide).max(initial=0.0))

    def add(self, index, value):
        return np.stack([np.bincount(index, value[:, k], self.count) for k in range(3)], axis=1)

    def middle(self, p):
        return self.add(self.near_a, p[self.near_b]) / self.valence

    def normals(self, p):
        a, b, c = (p[self.tri[:, k]] for k in range(3))
        w = np.cross(b - a, c - a)
        return _unit(self.add(self.tri.T.ravel(), np.concatenate([w, w, w])))

    def inward(self, p):
        """From each vertex toward the cloth round it: at a border, into the piece."""
        return self.add(self.all_a, p[self.all_b]) / self.degree - p

    def to_size(self, p, low, high, urgent=False, far=0, lack=None, hold=None, walls=()):
        """The mean way of each vertex to the nearest triangles strained between
        *low* and *high*, and the largest strain there is. *urgent*: one over its
        limit counts for more, or the cloth round it, in order itself, would leave
        it to give way alone."""
        a, b, c = (p[self.cut[:, k]] for k in range(3))
        u = (b - a) / self.ux[:, None]
        v = ((c - a) - self.vx[:, None] * u) / self.vy[:, None]
        # F = [u v]; the squared strains are the eigenvalues of F^T F.
        uu, uv, vv = _dot(u, u), _dot(u, v), _dot(v, v)
        mean, half = 0.5 * (uu + vv), 0.5 * (uu - vv)
        r = np.sqrt(half * half + uv * uv)
        big, small = mean + r, np.maximum(mean - r, 1e-12)
        s1, s2 = np.sqrt(np.maximum(big, 1e-12)), np.sqrt(small)
        t1, t2 = np.clip(s1, low, high) / s1, np.clip(s2, low, high) / s2
        beta = np.where(r > 1e-9, (t1 - t2) / np.maximum(2 * r, 1e-9), 0.0)
        alpha = t1 - beta * big
        u2 = (alpha + beta * uu)[:, None] * u + (beta * uv)[:, None] * v
        v2 = (beta * uv)[:, None] * u + (alpha + beta * vv)[:, None] * v
        e1 = self.ux[:, None] * u2
        e2 = self.vx[:, None] * u2 + self.vy[:, None] * v2
        center = (a + b + c) / 3.0
        first = center - (e1 + e2) / 3.0
        ways = np.concatenate([first - a, first + e1 - b, first + e2 - c])
        if not far and not urgent:
            return self.add(self.flat_index, ways) / self.around, float(s1.max(initial=0.0))
        weight = 1.0 + np.clip(400.0 * (s1 - self.most), 0.0, 9.0) if urgent else np.ones(len(s1))
        pull = self.add(self.flat_index, np.tile(weight, 3)[:, None] * ways)
        around = np.maximum(np.bincount(self.flat_index, np.tile(weight, 3), self.count), 1.0)[:, None]
        return self.spread(pull, weight, around, far, lack, hold, walls) if far else pull / around, float(s1.max(initial=0.0))

    def spread(self, pull, weight, around, rounds, lack=None, hold=None, walls=()):
        """The way that answers *pull* in all triangles together, not in each alone:
        what is long here is taken from cloth *rounds* edges off in one go. Conjugate
        gradients on the sum over the triangles, each to move as one, and over the
        stitches, whose ends are to close *lack* between them. *hold*: how much each
        vertex would rather stay, and its way back. *walls*: what lies too deep in
        something, as ``(vertices, their shares, the way out, how far)``."""
        held = self.free[:, None] == 0
        if self.table is None:
            self.table = self._table()
        near, slot = self.table
        share = np.bincount(slot, np.tile(weight, 6) / 3.0, near.size).reshape(near.shape)
        diagonal = share.sum(axis=1)
        loose = _LOOSE * around
        if hold is not None:
            loose = loose + hold[0] * around
            pull = pull + hold[0] * around * hold[1]
        own = diagonal[:, None] + loose
        diagonal = np.maximum(diagonal, 1e-9)[:, None] + loose

        ties = self.ties
        if lack is not None:
            ends = np.concatenate([ties.source, ties.corners.T.ravel()])
            part = np.concatenate([np.ones(len(ties.source)), -ties.weight.T.ravel()])[:, None]
            pull = pull + _STITCH * self.add(ends, part * np.tile(lack, (4, 1)))
            diagonal = diagonal + _STITCH * np.bincount(ends, part[:, 0] ** 2, self.count)[:, None]

        for ends_, part_, out, deep in walls:
            push = _WALL * (deep[:, None] * out)
            for k in range(ends_.shape[1]):
                pull = pull + self.add(ends_[:, k], part_[:, k, None] * push)
                diagonal = diagonal + _WALL * np.stack([np.bincount(
                    ends_[:, k], (part_[:, k] * out[:, j]) ** 2, self.count) for j in range(3)], axis=1)

        def through(x):
            out = own * x - np.einsum("nd,ndk->nk", share, x[near])
            if lack is not None:
                out += _STITCH * self.add(ends, part * np.tile(x[ties.source] - _target(ties, x), (4, 1)))
            for ends_, part_, way_out, _ in walls:
                along = _WALL * _dot((part_[:, :, None] * x[ends_]).sum(axis=1), way_out)[:, None] * way_out
                for k in range(ends_.shape[1]):
                    out += self.add(ends_[:, k], part_[:, k, None] * along)
            return out
        way = np.zeros_like(pull)
        rest = np.where(held, 0.0, pull)
        ahead = turn = rest / diagonal
        size = _whole_dot(rest, turn)
        for _ in range(rounds):
            back = np.where(held, 0.0, through(ahead))
            go = size / max(_whole_dot(ahead, back), 1e-30)
            way += go * ahead
            rest -= go * back
            turn = rest / diagonal
            size, last = _whole_dot(rest, turn), size
            ahead = turn + size / max(last, 1e-30) * ahead
        return way


def _in_columns(p, low, high):
    """``(point, box)`` of the points in the boxes from *low* to *high*, and of some
    beside them. The points stand in columns along the longest way, sorted by height."""
    base, size = p.min(axis=0), np.ptp(p, axis=0)
    up = int(size.argmax())
    across = [k for k in range(3) if k != up]
    cell = max(float(np.mean((high - low)[:, across])), 1e-9)
    column = np.floor((p[:, across] - base[across]) / cell).astype(np.int64)
    many = column.max(axis=0) + 1
    # One number for column and height, with some room between two columns.
    tall = 2.0 * float(size[up]) + 1.0
    where = (column[:, 0] * many[1] + column[:, 1]) * tall + p[:, up] - base[up]
    order = np.argsort(where, kind="stable")
    where = where[order]
    first = np.maximum(np.floor((low[:, across] - base[across]) / cell).astype(np.int64), 0)
    last = np.minimum(np.floor((high[:, across] - base[across]) / cell).astype(np.int64), many - 1)
    span = np.maximum(last - first + 1, 0)
    count = span.prod(axis=1)
    t = np.repeat(np.arange(len(low)), count)
    k = np.arange(len(t)) - np.repeat(np.cumsum(count) - count, count)
    foot = ((first[t, 0] + k // span[t, 1]) * many[1] + first[t, 1] + k % span[t, 1]) * tall - base[up]
    # A hair more, for what is rounded off.
    hair = 1e-6
    begin = np.searchsorted(where, foot + np.maximum(low[t, up], base[up] - 0.25) - hair, "left")
    end = np.searchsorted(where, foot + np.minimum(high[t, up], base[up] + size[up] + 0.25) + hair, "right")
    count = np.maximum(end - begin, 0)
    total = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
    return order[np.repeat(begin, count) + total], np.repeat(t, count)


def _over(cloth, p, reach, outer):
    """The points that lie over a triangle of the cloth, not beside it, within
    *reach*: ``(vertex, triangle, barycentric weights, signed height)``, the
    nearest triangle of each other piece, and of the own one on each side."""
    a, b, c = (p[cloth.tri[:, k]] for k in range(3))
    i, t = _in_columns(p, np.minimum(np.minimum(a, b), c) - reach, np.maximum(np.maximum(a, b), c) + reach)
    # Most lie beside the triangle or far off its plane. A quick look, with a little to
    # spare, leaves few for the exact one below.
    u, v = b - a, c - a
    n = np.cross(u, v)
    nn = np.maximum(_dot(n, n), 1e-30)[:, None]
    for way, least, most in ((np.cross(v, n) / nn, -2e-3, 1.003), (np.cross(n, u) / nn, -2e-3, 1.003),
                             (n / np.sqrt(nn), -1.001 * reach, 1.001 * reach)):
        far = _dot(a, way)
        at = sum(p[i, k] * way[t, k] for k in range(3)) - far[t]
        keep = (at >= least) & (at <= most)
        i, t = i[keep], t[keep]
    same = cloth.piece[i] == cloth.owner[t]
    one, two, three = (cloth.tri[t, k] for k in range(3))
    away = cloth.rest[i] - (cloth.rest[one] + cloth.rest[two] + cloth.rest[three]) / 3.0
    far = _dot(away, away) > (1.2 * cloth.edge) ** 2
    keep = ~same | (far & (one != i) & (two != i) & (three != i))
    i, t = i[keep], t[keep]
    a, b, c = a[t], b[t], c[t]
    u, v, d = b - a, c - a, p[i] - a
    n = np.cross(u, v)
    nn = np.maximum(_dot(n, n), 1e-30)
    w1 = _dot(np.cross(d, v), n) / nn
    w2 = _dot(np.cross(u, d), n) / nn
    w = np.stack([1.0 - w1 - w2, w1, w2], axis=1)
    high = _dot(d, n) / np.sqrt(nn)
    keep = (np.minimum(np.minimum(w[:, 0], w1), w2) >= -1e-3) & (np.abs(high) <= reach)
    i, t, w, high = i[keep], t[keep], w[keep], high[keep]
    where = 2 * cloth.owner[t] + ((cloth.piece[i] == cloth.owner[t]) & (high * outer[t] < 0))
    order = np.lexsort((t, np.abs(high), where, i))
    i, t, w, high, where = i[order], t[order], w[order], high[order], where[order]
    first = np.ones(len(i), bool)
    first[1:] = (i[1:] != i[:-1]) | (where[1:] != where[:-1])
    return i[first], t[first], w[first], high[first]


class _Layers:
    """On which side of the cloth near it each vertex stays: the one it is on.

    Only for two pieces whose order was told is it the side of that order, and only
    while they lie on each other: where no more than their borders meet, the order
    would push neighbors through each other. A side
    remembered from the start is no help: cloth that starts crossed remembers wrong
    ones, and those pull more cloth through. What is left crossing is resolved at
    the end."""

    def __init__(self, cloth, p, out, reach, order):
        self.cloth = cloth
        count = len(cloth.base) - 1
        # Which face of the cloth is outside, held from the start (between the legs
        # the nearest part of the figure, and its way out, change as the cloth
        # moves): what the figure's way out says, evened out over the piece, and
        # where that says little, what most of the piece says.
        # A fold turns the outer face, so nothing is evened out across one.
        a, b, c = (p[cloth.tri[:, k]] for k in range(3))
        lean = _dot(_unit(np.cross(b - a, c - a)), _unit(out[cloth.tri].sum(axis=1)))
        most = np.where(np.bincount(cloth.owner, lean, count) < 0, -1.0, 1.0)[cloth.owner]
        one, two = cloth.beside[cloth.bend > _TURN].T
        one, two = np.concatenate([one, two]), np.concatenate([two, one])
        many = 1.0 + np.bincount(one, minlength=len(lean))
        for _ in range(12):
            lean = (lean + np.bincount(one, lean[two], len(lean))) / many
        self.outer = np.where(np.abs(lean) > 0.3, np.sign(lean), most)
        self.told = np.zeros((count, count))
        self.rims = self.unread = None
        for low in range(count):
            for top in range(count):
                if order[low] is not None and order[top] is not None and order[low] != order[top]:
                    self.told[top, low] = 1.0 if order[top] > order[low] else -1.0

    def keep_off_rims(self, p, reach, crossed):
        """Hold the cloth on its side of the held pieces beyond their edges too, or it
        slides behind a hem from below. For the pairs that do not cross at the start,
        *crossed* being those that do, and lie on one side of each other once near."""
        cloth = self.cloth
        held = np.array([bool(cloth.held[a:b].all()) for a, b in zip(cloth.base[:-1], cloth.base[1:])])
        unread = ~held[:, None] & held[None]
        one, two = cloth.owner[crossed].T
        unread[one, two] = unread[two, one] = False
        if not unread.any():
            return
        # The edges of one triangle, with that and its third corner.
        t = np.flatnonzero(held[cloth.owner])
        ring = np.concatenate([cloth.tri[t][:, [0, 1, 2]], cloth.tri[t][:, [1, 2, 0]], cloth.tri[t][:, [2, 0, 1]]])
        t = np.tile(t, 3)
        _, index, count = np.unique(np.sort(ring[:, :2], axis=1), axis=0, return_inverse=True, return_counts=True)
        rim = count[index.ravel()] == 1
        self.rims, self.unread = (np.zeros(unread.shape), ring[rim], t[rim]), unread
        i, t, _, high = _over(cloth, p, reach, self.outer)
        self._read_sides(i, t, high)

    def _read_sides(self, i, t, high):
        """See on which side of a held piece each piece is that has now come near it."""
        cloth, side = self.cloth, self.rims[0]
        count = len(side)
        a, b = cloth.piece[i], cloth.owner[t]
        new = self.unread[a, b]
        at = a[new] * count + b[new]
        many = np.bincount(at, minlength=count * count).reshape(count, count)
        mean = np.bincount(at, np.sign(high[new]) * self.outer[t[new]], count * count).reshape(count, count)
        near = many >= _NEAR_BY
        side[near] = np.where(np.abs(mean) >= _ONE_SIDE * many, np.sign(mean), 0.0)[near]
        self.unread &= ~near

    def beyond_rims(self, p, reach):
        """The contacts of the points a little past the rims."""
        cloth = self.cloth
        side, ring, own = self.rims
        a, b, c = (p[ring[:, k]] for k in range(3))
        far = cloth.edge
        i, k = _in_columns(p, np.minimum(a, b) - far, np.maximum(a, b) + far)
        s = side[cloth.piece[i], cloth.owner[own[k]]]
        i, k, s = i[s != 0], k[s != 0], s[s != 0]
        along = b - a
        long = np.maximum(np.linalg.norm(along, axis=1), 1e-12)
        along = along / long[:, None]
        up = _unit(np.cross(along, c - a))
        off = np.cross(along, up)
        deep = _dot(c - a, off)
        d = p[i] - a[k]
        # In the plane of the triangle, *past* its edge, away from the third corner.
        past, share, high = _dot(d, off[k]), _dot(d, along[k]) / long[k], _dot(d, up[k])
        keep = (past > 0) & (past < far) & (share >= -1e-3) & (share <= 1.001) & (np.abs(high) <= reach)
        i, k, s, past, share, high = (x[keep] for x in (i, k, s, past, share, high))
        third = past / deep[k]
        lean = _dot(c - a, along)[k] / long[k]
        w = np.stack([1.0 - share - third * (1.0 - lean), share - third * lean, third], axis=1)
        w[:, 0] = 1.0 - w[:, 1] - w[:, 2]
        t = own[k]
        # In the order of the corners of the triangle.
        first = (cloth.tri[t] == ring[k, 0][:, None]).argmax(axis=1)
        w = np.take_along_axis(w, (np.arange(3)[None] - first[:, None]) % 3, axis=1)
        q = p[cloth.tri[t]]
        face = _unit(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]))
        side = s * self.outer[t]
        high = _dot(p[i] - (w[:, :, None] * q).sum(axis=1), face)
        one, two = cloth.piece[i], cloth.owner[t]
        margin = cloth.offset[one] + cloth.offset[two] + 0.5 * (cloth.gap[one] + cloth.gap[two]) - _DIP * past
        return i, t, w, side, margin, high * side

    def normals(self, p):
        """The way out of the outer face at each vertex."""
        cloth = self.cloth
        a, b, c = (p[cloth.tri[:, k]] for k in range(3))
        w = np.cross(b - a, c - a) * self.outer[:, None]
        return _unit(cloth.add(cloth.tri.T.ravel(), np.concatenate([w, w, w])))

    def contacts(self, p, reach, tied, through=None):
        """``(vertex, triangle, weights, side, margin, height)`` of the points to
        keep *margin* off a triangle, on the *side* of its normal."""
        cloth = self.cloth
        i, t, w, high = _over(cloth, p, reach, self.outer)
        if self.rims is not None:
            self._read_sides(i, t, high)
        a, b = cloth.piece[i], cloth.owner[t]
        lies = ~(cloth.border[i] & cloth.border[cloth.tri[t]].any(axis=1))
        on = np.zeros(self.told.shape, bool)
        on[a[lies], b[lies]] = True
        told = np.where((on | on.T)[a, b], self.told[a, b], 0.0) * self.outer[t]
        side = np.where(told != 0, told, np.sign(high))
        if through is not None:
            side = np.where(told != 0, side, side * through.turn(cloth, i, t))
        # The end of a tie is not over the edge it is sewn to.
        keep = (side != 0) & ~(tied[i][:, None] == cloth.tri[t]).any(axis=1) \
            & ~(cloth.welded[i][:, None] == cloth.welded[cloth.tri[t]]).any(axis=1)
        i, t, w, side, high = i[keep], t[keep], w[keep], side[keep], high[keep]
        a, b = cloth.piece[i], cloth.owner[t]
        margin = cloth.offset[a] + cloth.offset[b] + 0.5 * (cloth.gap[a] + cloth.gap[b])
        near = i, t, w, side, margin, high * side
        if self.rims is None:
            return near
        return tuple(np.concatenate(both) for both in zip(near, self.beyond_rims(p, reach)))


def find_crossings(cloth_points, cloth_tri, solid_points, solid_tri, chunk=100_000, welded=None):
    """``(vertices of the cloth that cross the figure, pairs of cloth triangles
    that cross, number of crossing pairs of triangles)``. Vertices of the cloth with
    the same number in *welded* are one corner."""
    from .shell_untangle import _box_pairs
    from .start_check import _edge_pierces as edge_pierces
    from .start_check import planes_apart, triangles_cross

    corners = solid_points[solid_tri]
    low, high = corners.min(axis=1), corners.max(axis=1)
    near = np.all((high >= cloth_points.min(axis=0)) & (low <= cloth_points.max(axis=0)), axis=1)
    points = np.concatenate([cloth_points, solid_points])
    tri = np.concatenate([cloth_tri, solid_tri[near] + len(cloth_points)])
    corners = points[tri]
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    count = len(cloth_tri)
    names = tri if welded is None else np.concatenate([welded, np.arange(len(solid_points)) + len(cloth_points)])[tri]
    # Not the pairs of two triangles of the figure.
    i, j = _box_pairs(np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c), among=count)
    body, cross, total = [np.zeros(0, np.int64)], [np.zeros((0, 2), np.int64)], 0
    for at in range(0, len(i), chunk):
        a, b = i[at:at + chunk], j[at:at + chunk]
        # How many corners they share, column by column: most have two in common.
        many = np.zeros(len(a), np.int8)
        ends = [names[b, k] for k in range(3)]
        for k in range(3):
            own = names[a, k]
            for other in ends:
                many += own == other
        # Two that share one corner cross where the side off it pierces the other.
        one = np.flatnonzero(many == 1)
        c, d = a[one], b[one]
        same = names[c][:, :, None] == names[d][:, None, :]
        hit = np.zeros(len(one), bool)
        for e, f, at in ((c, d, same.any(axis=2)), (d, c, same.any(axis=1))):
            k = at.argmax(axis=1)
            hit |= edge_pierces(corners[e, (k + 1) % 3], corners[e, (k + 2) % 3],
                                corners[f, 0], corners[f, 1], corners[f, 2])
        c, d = c[hit], d[hit]
        a, b = a[many == 0], b[many == 0]
        keep = ~planes_apart(corners[a], corners[b], 0.0)
        a, b = a[keep], b[keep]
        keep = triangles_cross(corners[a], corners[b])
        a, b = np.concatenate([a[keep], c]), np.concatenate([b[keep], d])
        total += len(a)
        both = b < count
        cross.append(np.stack([a[both], b[both]], axis=1))
        body.append(tri[a[~both]].ravel())
    return np.unique(np.concatenate(body)), np.concatenate(cross), total


def _well_laid(cloth, p, ties, pairs, inside, called):
    """Which pieces can stay as they are: those of a garment on which the start check
    finds nothing and whose pieces all lie near what they are sewn to. In a garment
    with one piece that has to move, or that is *called*, the others go along. Those
    that are held count as well laid."""
    count = len(cloth.base) - 1
    crossed = np.unique(np.concatenate([
        cloth.owner[np.asarray(pairs, dtype=np.int64).ravel()], cloth.piece[np.asarray(inside, dtype=np.int64)]]))
    held = np.bincount(cloth.piece, ~cloth.held, count) == 0
    fine = cloth.sound & ~called
    fine[crossed] = False
    size = np.array([np.ptp(cloth.rest[a:b], axis=0).max(initial=0.0) for a, b in zip(cloth.base[:-1], cloth.base[1:])])
    gap = np.linalg.norm(_target(ties, p) - p[ties.source], axis=1)
    one, two = cloth.piece[ties.source], cloth.piece[ties.corners[np.arange(len(gap)), ties.weight.argmax(axis=1)]]
    for end in (one, two):
        fine[end[gap > _NEAR * size[end]]] = False
    apart = np.linalg.norm(cloth.join(p, True) - cloth.join(p), axis=1) > 1e-9
    fine[cloth.piece[apart]] = False
    fine |= held
    # What stays anyway passes nothing on from one garment to another.
    link = ~held[one] & ~held[two]
    part = _parts(np.stack([one[link], two[link]], axis=1), count)
    return (np.bincount(part, ~fine, count) == 0)[part]


def _in_shape(cloth, p, ties, pairs, inside):
    """Which pieces lie as they shall already: as large as cut, crossing nothing,
    and close to all they are sewn to."""
    count = len(cloth.base) - 1
    fine = np.array([a < b and not cloth.held[a:b].all() for a, b in zip(cloth.base[:-1], cloth.base[1:])])
    off = np.abs(cloth.strain(p) - 1.0).max(axis=1) > _TRUE
    fine[cloth.piece[cloth.cut[off, 0]]] = False
    fine[cloth.owner[np.asarray(pairs, dtype=np.int64).ravel()]] = False
    fine[cloth.piece[np.asarray(inside, dtype=np.int64)]] = False
    size = np.array([np.ptp(p[a:b], axis=0).max(initial=0.0) for a, b in zip(cloth.base[:-1], cloth.base[1:])])
    gap = np.linalg.norm(_target(ties, p) - p[ties.source], axis=1)
    sewn = np.zeros(count, bool)
    for end in (cloth.piece[ties.source], cloth.piece[ties.corners[:, 0]]):
        sewn[end] = True
        fine[end[gap > _NEAR * size[end]]] = False
    return np.flatnonzero(fine & sewn)


def surface_ways(points, tri):
    """A function that gives the way out of a surface at places on its triangles, for
    the points they are the nearest to.

    On an edge or a corner no one triangle tells inside from outside (over the rim
    of a neckline its narrow side says inside): there it is the mean of the triangles
    that meet, each by its angle. Beyond an edge that ends the surface it is the way
    from there to the point: a cuff that stands open has cloth on both sides of it."""
    corners = points[tri]
    ahead, back = np.roll(corners, -1, axis=1) - corners, np.roll(corners, 1, axis=1) - corners
    face = np.cross(ahead[:, 0], back[:, 0])
    double = np.maximum(np.linalg.norm(face, axis=1), 1e-30)
    face = _unit(face)
    angle = np.arctan2(np.linalg.norm(np.cross(ahead, back), axis=2), (ahead * back).sum(axis=2))
    corner = np.zeros((len(points), 3))
    np.add.at(corner, tri.ravel(), (angle[:, :, None] * face[:, None, :]).reshape(-1, 3))
    # The edge across from each corner.
    ends = np.sort(np.stack([np.roll(tri, -1, axis=1), np.roll(tri, 1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    _, edge = np.unique(ends, axis=0, return_inverse=True)
    edge = edge.reshape(-1, 3)
    side = np.zeros((edge.max(initial=-1) + 1, 3))
    np.add.at(side, edge.ravel(), np.repeat(face, 3, axis=0))
    free = np.bincount(edge.ravel()) == 1
    ends = np.unique(ends, axis=0)
    rim = np.zeros(len(points), bool)
    rim[ends[free].ravel()] = True

    def ways(q, at, p):
        c = corners[at]
        share = np.stack([
            _dot(np.cross(c[:, (k + 1) % 3] - q, c[:, (k + 2) % 3] - q), face[at]) for k in range(3)],
            axis=1) / double[at, None]
        none = share < 1e-4
        way = face[at]
        some = none.sum(axis=1)
        one = np.flatnonzero(some == 1)
        way[one] = side[edge[at[one], none[one].argmax(axis=1)]]
        two = np.flatnonzero(some >= 2)
        way[two] = corner[tri[at[two], share[two].argmax(axis=1)]]
        long = np.linalg.norm(way, axis=1)
        way = np.where((long > 1e-9)[:, None], way / np.maximum(long, 1e-30)[:, None], face[at])
        last = np.zeros(len(q), bool)
        last[one] = free[edge[at[one], none[one].argmax(axis=1)]]
        last[two] = rim[tri[at[two], share[two].argmax(axis=1)]]
        far = np.linalg.norm(p - q, axis=1)
        past = last & (far > 1e-4)
        way[past] = (p - q)[past] / far[past, None]
        return way

    return ways


def _way_out(nearest):
    """*nearest* with the way from the nearest point to the asked one in place of
    the normal of the face it is on: beside the edge of a hem or a lip that face
    looks along the cloth, and would hold it there."""
    def ask(p):
        q, normal = nearest(p)
        d = p - q
        far = np.linalg.norm(d, axis=1)
        side = np.where(_dot(d, normal) < -0.3 * far, -1.0, 1.0)
        return q, np.where((far > 1e-4)[:, None], side[:, None] * d / np.maximum(far, 1e-12)[:, None], normal)
    return ask


class _Figure:
    """The part of the figure each vertex lies on, and how far off it may be.

    Between two parts that face each other (the thighs, an arm and the side) the
    nearest point jumps from one to the other in the middle. A vertex keeps to the
    part it, and most of the cloth round it, started on, and goes no farther than
    the middle: so the two layers there never meet."""

    def __init__(self, cloth, nearest, p, room, least, reach):
        self.cloth, self.nearest = cloth, nearest
        self.full, self.least, self.reach = room, least, reach
        # A layer on each side, as far off as they like to be.
        self.layer = float((2.0 * cloth.offset + cloth.gap).max())
        self.wide = 1.6 * (2.0 * float(room.max()) + self.layer)
        self.q, self.out = nearest(p)
        self.at = p.copy()
        self.low, self.top = room.copy(), np.full(len(p), np.inf)
        self.q2, self.out2 = self.q.copy(), self.out.copy()
        self._turn_out(np.arange(len(p)))
        self._even_sides(40)

    def _even_sides(self, rounds):
        """A vertex between two parts on the one the cloth of its piece leads to
        from where there is but one."""
        cloth = self.cloth
        between = np.isfinite(self.top)
        if not between.any():
            return
        some = between[cloth.all_a]
        one, two = cloth.all_a[some], cloth.all_b[some]
        way = np.where(between[:, None], 0.0, self.out)
        for _ in range(rounds):
            way[between] = (cloth.add(one, way[two]) / cloth.degree)[between]
        other = np.flatnonzero(between & (_dot(way, self.out) < -0.02))
        self.q[other], self.out[other], self.q2[other], self.out2[other] = (
            self.q2[other], self.out2[other], self.q[other], self.out[other])

    def _turn_out(self, ask):
        """The part that faces the one of the vertices *ask*, and the room it leaves."""
        q, out = self.q[ask], self.out[ask]
        q2, out2 = self.nearest(q + self.wide * out)
        across = _dot(q2 - q, out)
        facing = (_dot(out, out2) < -0.3) & (across > 0) & (across < 2.0 * self.wide)
        fits = np.maximum(0.5 * (across - self.layer), self.least[ask])
        self.low[ask] = np.where(facing, np.minimum(fits, self.full[ask]), self.full[ask])
        self.top[ask] = np.where(facing, fits, np.inf)
        self.q2[ask], self.out2[ask] = q2, out2

    def follow(self, p):
        """Ask again for the vertices that moved, or that may have come near."""
        gone = np.linalg.norm(p - self.at, axis=1)
        high = np.linalg.norm(self.at - self.q, axis=1)
        ask = np.flatnonzero(gone > np.maximum(0.1 * self.reach, 0.3 * (high - self.full)))
        if not len(ask):
            return
        q, out = self.nearest(p[ask])
        # Past the middle: from the part it was on, not the one it came near.
        gone = np.isfinite(self.top[ask]) & (_dot(out, self.out[ask]) < -0.3)
        back = ask[gone]
        if len(back):
            d = p[back] - self.q[back]
            along = d - _dot(d, self.out[back])[:, None] * self.out[back]
            q[gone], out[gone] = self.nearest(self.q[back] + along)
        self.q[ask], self.out[ask], self.at[ask] = q, out, p[ask]
        self._turn_out(ask)
        self._even_sides(40)

    def push(self, p, extra):
        """How far along `out` each vertex has to go."""
        high = _dot(p - self.q, self.out)
        top = np.maximum(self.top, self.low)
        low = np.minimum(self.low + extra, top)
        return np.maximum(low - high, 0.0) - np.maximum(high - top, 0.0)


class _Weight:
    """Cloth sewn together does not climb the figure to where it is narrower: its top
    stays about where it was, unless pins hold it anyway."""

    def __init__(self, cloth, p, climb):
        self.part = _parts(np.concatenate([
            cloth.edges, np.stack([np.repeat(cloth.ties.source, 3), cloth.ties.corners.ravel()], axis=1)]), cloth.count)
        self.top = np.zeros(cloth.count, bool)
        for part in np.unique(self.part):
            here = np.flatnonzero(self.part == part)
            if cloth.free[here].all():
                self.top[here[p[here, 1] >= np.quantile(p[here, 1], 0.9)]] = True
        self.many = np.maximum(np.bincount(self.part[self.top], minlength=cloth.count), 1)
        self.free, self.count = cloth.free, cloth.count
        self.high = self.height(p) + climb

    def height(self, p):
        return np.bincount(self.part[self.top], p[self.top, 1], self.count) / self.many

    def down(self, p):
        p = p.copy()
        p[:, 1] -= np.maximum(self.height(p) - self.high, 0.0)[self.part] * self.free
        return p


class _Through:
    """Cloth that has gone through cloth, and the way back.

    Cut along the edges that pierce a triangle, the cloth falls into its main part
    and small patches: those are on the wrong side. An edge that pierces a triangle
    without such a patch slides off it over the nearest side of the triangle."""

    def __init__(self, cloth, p, pairs):
        both = np.concatenate([pairs, pairs[:, ::-1]])
        one, t = np.repeat(both[:, 0], 3), np.repeat(both[:, 1], 3)
        turn = np.tile(np.arange(3), len(both))
        a, b = cloth.tri[one, turn], cloth.tri[one, (turn + 1) % 3]
        a, b = np.minimum(a, b), np.maximum(a, b)
        q, u, v = (p[cloth.tri[t, k]] for k in range(3))
        u, v = u - q, v - q
        n = np.cross(u, v)
        up, down = _dot(p[a] - q, n), _dot(p[b] - q, n)
        cut = up * down < 0
        share = np.where(cut, up / np.where(cut, up - down, 1.0), 0.0)
        x = p[a] + share[:, None] * (p[b] - p[a]) - q
        nn = np.maximum(_dot(n, n), 1e-30)
        w1, w2 = _dot(np.cross(x, v), n) / nn, _dot(np.cross(u, x), n) / nn
        w = np.stack([1.0 - w1 - w2, w1, w2], axis=1)
        cut &= w.min(axis=1) >= 0
        a, b, t, w = a[cut], b[cut], t[cut], w[cut]
        size = cloth.count
        cut_edges = np.unique(a * size + b)
        keep = ~np.isin(cloth.edges[:, 0] * size + cloth.edges[:, 1], cut_edges)
        label = _parts(cloth.edges[keep], size)
        many = np.bincount(label, minlength=size)
        whole = np.bincount(cloth.piece, minlength=len(cloth.base) - 1)
        self.wrong = many[label] < 0.2 * whole[cloth.piece]
        # The pieces a patch has gone through.
        count = len(cloth.base) - 1
        met = np.zeros((size, count), bool)
        other = cloth.owner[t]
        met[label[a], other] = met[label[b], other] = True
        self.met = met[label]
        # The edges with no patch at either end or at the triangle.
        lone = ~(self.wrong[a] | self.wrong[b] | self.wrong[cloth.tri[t]].any(axis=1))
        a, b, t, w = a[lone], b[lone], t[lone], w[lone]
        k = w.argmin(axis=1)
        row = np.arange(len(t))
        self.edge = np.stack([a, b], axis=1)
        self.side = np.stack([cloth.tri[t, (k + 1) % 3], cloth.tri[t, (k + 2) % 3]], axis=1)
        far = cloth.tri[t, k]
        self.out = p[self.side].mean(axis=1) - p[far] if len(row) else np.zeros((0, 3))
        i, j = cloth.piece[a], cloth.owner[t]
        self.margin = cloth.offset[i] + cloth.offset[j] + 0.5 * (cloth.gap[i] + cloth.gap[j])

    def turn(self, cloth, i, t):
        """-1 for the points and triangles that have to change sides, else 1."""
        b = cloth.owner[t]
        a = cloth.piece[i]
        corner = cloth.tri[t]
        point = self.wrong[i] & self.met[i, b]
        plate = (self.wrong[corner] & self.met[corner, a[:, None]]).any(axis=1)
        return np.where(point | plate, -1.0, 1.0)

    def slide(self, cloth, p):
        """The lone edges moved off over the side of the triangle they pierce."""
        if not len(self.edge):
            return p
        a, b, c, d = p[self.edge[:, 0]], p[self.edge[:, 1]], p[self.side[:, 0]], p[self.side[:, 1]]
        way = np.cross(b - a, d - c)
        long = np.linalg.norm(way, axis=1)
        good = long > 0.1 * np.linalg.norm(b - a, axis=1) * np.linalg.norm(d - c, axis=1)
        way = _unit(way) * np.where(_dot(way, self.out) < 0, -1.0, 1.0)[:, None]
        deep = np.where(good, np.maximum(self.margin - _dot(a - c, way), 0.0), 0.0)
        pull = 0.5 * deep[:, None] * way
        index = np.concatenate([self.edge, self.side], axis=1).T.ravel()
        many = np.maximum(np.bincount(index, minlength=cloth.count), 1)[:, None]
        return p + cloth.add(index, np.concatenate([pull, pull, -pull, -pull])) / many * cloth.free[:, None]


def _nearest_between(a, b):
    """The nearest points of triangles that do not cross, as weights of the corners
    of each, all ``(n, 3)``."""
    count = len(a)
    best = np.full(count, np.inf)
    out = np.zeros((2, count, 3))

    def take(x, y, use):
        gap = np.einsum("ij,ijk->ik", x, a) - np.einsum("ij,ijk->ik", y, b)
        far = np.where(use, _dot(gap, gap), np.inf)
        less = far < best
        best[less] = far[less]
        out[0][less], out[1][less] = x[less], y[less]

    corner = np.eye(3)
    # A corner over the inside of the other triangle, or else two edges.
    for one, two, turned in ((a, b, False), (b, a, True)):
        u, v = two[:, 1] - two[:, 0], two[:, 2] - two[:, 0]
        n = np.cross(u, v)
        size = np.maximum(_dot(n, n), 1e-30)
        for k in range(3):
            r = one[:, k] - two[:, 0]
            s, t = _dot(np.cross(r, v), n) / size, _dot(np.cross(u, r), n) / size
            w = np.stack([1.0 - s - t, s, t], axis=1)
            point = np.broadcast_to(corner[k], (count, 3))
            take(*((w, point) if turned else (point, w)), (w >= 0).all(axis=1))
    for k in range(3):
        for m in range(3):
            p, q = a[:, k], b[:, m]
            d, e, r = a[:, (k + 1) % 3] - p, b[:, (m + 1) % 3] - q, p - q
            dd, ee, de = np.maximum(_dot(d, d), 1e-30), np.maximum(_dot(e, e), 1e-30), _dot(d, e)
            c, f = _dot(d, r), _dot(e, r)
            s = np.clip((de * f - c * ee) / np.maximum(dd * ee - de * de, 1e-12 * dd * ee), 0.0, 1.0)
            t = np.clip((de * s + f) / ee, 0.0, 1.0)
            s = np.clip((de * t - c) / dd, 0.0, 1.0)
            take((1.0 - s)[:, None] * corner[k] + s[:, None] * corner[(k + 1) % 3],
                 (1.0 - t)[:, None] * corner[m] + t[:, None] * corner[(m + 1) % 3], np.ones(count, bool))
    return out


def _give_room(cloth, p, tri, pairs):
    """*p* with the triangles *pairs* names moved apart to what the solver asks for."""
    i, j = pairs
    at = np.concatenate([tri[i], tri[j]], axis=1)
    need = _ROOM * (cloth.offset[cloth.piece[tri[i, 0]]] + cloth.offset[cloth.piece[tri[j, 0]]])
    many = np.maximum(np.bincount(at.ravel(), minlength=cloth.count), 1.0)[:, None]
    for _ in range(_ROOM_ROUNDS):
        one, two = _nearest_between(p[tri[i]], p[tri[j]])
        w = np.concatenate([one, -two], axis=1)
        gap = (w[:, :, None] * p[at]).sum(axis=1)
        far = np.linalg.norm(gap, axis=1)
        short = np.maximum(need - far, 0.0)
        if not short.any():
            break
        lever = np.maximum((w ** 2 * cloth.free[at]).sum(axis=1), 1e-9)
        push = (short / lever)[:, None, None] * w[:, :, None] * _unit(gap)[:, None, :]
        # Where many push one vertex they share the way.
        p = cloth.join(p + cloth.add(at.T.ravel(), push.transpose(1, 0, 2).reshape(-1, 3))
                       / np.sqrt(many) * cloth.free[:, None])
    return p


def _around(cloth, vertices, rings):
    """1 at *vertices* and *rings* edges round them, across seams too, 0 elsewhere,
    evened out between."""
    ties = cloth.ties
    ends = np.concatenate([ties.source[:, None], ties.corners], axis=1)
    near = np.zeros(cloth.count, bool)
    near[vertices] = True
    share = near.astype(np.float64)
    for k in range(rings + 3):
        near[np.unique(cloth.edges[near[cloth.edges].any(axis=1)])] = True
        near[np.unique(ends[near[ends].any(axis=1)])] = True
        share[near & (share == 0)] = min(1.0, (rings + 3 - k) / 4.0)
    return share


def _places(cloth, near, pairs):
    """The place each vertex of *near* belongs to, named by a vertex of it: cloth that
    hangs together, is sewn together or crosses."""
    ties = cloth.ties
    links = np.concatenate([
        cloth.edges, *(np.stack([ties.source, ties.corners[:, k]], axis=1) for k in range(3))])
    links = links[near[links].all(axis=1)]
    return _parts(np.concatenate([links, *(
        np.stack([cloth.tri[pairs[:, 0], 0], cloth.tri[pairs[:, m], k]], axis=1) for m in (0, 1) for k in range(3))]),
        cloth.count)


def _straight(rest, edges):
    """Which of the *edges* belong to a run of _LINE or more that goes on straight in
    the cut."""
    if not len(edges):
        return np.zeros(0, bool)
    vertex = edges.T.ravel()
    edge = np.tile(np.arange(len(edges)), 2)
    way = _unit(rest[edges[:, 1]] - rest[edges[:, 0]])
    way = np.concatenate([way, -way])                  # away from the vertex
    order = np.argsort(vertex, kind="stable")
    vertex, edge, way = vertex[order], edge[order], way[order]
    links = []
    for k in range(1, int(np.bincount(vertex).max())):
        on = (vertex[k:] == vertex[:-k]) & (_dot(way[k:], way[:-k]) < -0.9)
        links.append(np.stack([edge[k:][on], edge[:-k][on]], axis=1))
    run = _parts(np.concatenate(links), len(edges)) if links else np.arange(len(edges))
    return np.bincount(run, minlength=len(edges))[run] >= _LINE


def _parts(edges, count):
    """The connected part of each vertex, named by its first vertex."""
    label = np.arange(count)
    while True:
        old = label.copy()
        low = np.minimum(label[edges[:, 0]], label[edges[:, 1]])
        np.minimum.at(label, label[edges[:, 0]], low)
        np.minimum.at(label, label[edges[:, 1]], low)
        label = label[label]
        if (label == old).all():
            return label


class _Seams:
    """The way across each stitch, from the one cloth to the other.

    One stitch alone says little about it where the cloth is still rough, so the
    way is evened out along the seam. The rows beside a seam stay on their own side
    of it: without that the two cloths pass through each other next to it."""

    def __init__(self, cloth, layers):
        self.cloth, self.layers = cloth, layers
        ties = cloth.ties
        self.near = ties.corners[np.arange(len(ties.source)), ties.weight.argmax(axis=1)]
        self.edge = (cloth.border[ties.corners] | (ties.weight < 1e-6)).all(axis=1)
        # Stitches beside each other: from the same or neighboring vertices to the
        # same or neighboring ones.
        n = cloth.count
        linked = np.unique(np.concatenate([
            cloth.edges[:, 0] * n + cloth.edges[:, 1], cloth.edges[:, 1] * n + cloth.edges[:, 0],
            np.arange(n) * (n + 1)]))
        order = np.argsort(ties.source, kind="stable")
        starts = ties.source[order]
        one, two = [], []
        first, last = np.searchsorted(starts, np.arange(n), "left"), np.searchsorted(starts, np.arange(n), "right")
        for a, b in cloth.edges[(last - first)[cloth.edges].min(axis=1) > 0].tolist():
            for k in order[first[a]:last[a]].tolist():
                for m in order[first[b]:last[b]].tolist():
                    one.append(k)
                    two.append(m)
        one, two = np.array(one, np.int64), np.array(two, np.int64)
        reach = np.zeros(len(one), bool)
        for i in range(3):
            for j in range(3):
                reach |= np.isin(ties.corners[one, i] * n + ties.corners[two, j], linked)
        self.one, self.two = np.concatenate([one[reach], two[reach]]), np.concatenate([two[reach], one[reach]])
        self.way = np.zeros((len(ties.source), 3))
        # The rows beside: (vertex, stitch, side).
        sewn = np.zeros(n, bool)
        sewn[ties.source] = True
        sewn[ties.corners[ties.weight > 1e-6]] = True
        self.row, self.tie, self.sign = [], [], []
        for ends, side, use in ((ties.source, -1.0, cloth.border[ties.source]), (self.near, 1.0, self.edge)):
            index = np.argsort(cloth.all_a, kind="stable")
            begin = np.searchsorted(cloth.all_a[index], ends, "left")
            count = np.where(use, np.searchsorted(cloth.all_a[index], ends, "right") - begin, 0)
            tie = np.repeat(np.arange(len(ends)), count)
            row = cloth.all_b[index][np.repeat(begin, count) + np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)]
            keep = ~sewn[row]
            self.row.append(row[keep])
            self.tie.append(tie[keep])
            self.sign.append(np.full(int(keep.sum()), side))
        self.row, self.tie, self.sign = (np.concatenate(x) for x in (self.row, self.tie, self.sign))
        # In a corner between two seams neither one says where the cloth goes.
        count = len(cloth.base) - 1
        seam = cloth.piece[ties.source] * count + cloth.piece[ties.corners[:, 0]]
        low, high = np.full(n, count * count), np.full(n, -1)
        np.minimum.at(low, self.row, seam[self.tie])
        np.maximum.at(high, self.row, seam[self.tie])
        one = low[self.row] == high[self.row]
        # Nor does a dart near its point, where its edges are closer than a seam's
        # and a vertex can lie beside both.
        sides = np.bincount(self.row, minlength=n), np.abs(np.bincount(self.row, self.sign, n))
        one &= (sides[0] == sides[1])[self.row]
        full = np.zeros(count * count)
        np.maximum.at(full, seam, ties.keep)
        one &= (ties.keep > 0.99 * full[seam])[self.tie]
        self.row, self.tie, self.sign = self.row[one], self.tie[one], self.sign[one]
        self.many = np.maximum(np.bincount(self.row, minlength=n), 1)[:, None]

    def look(self, p, out):
        """Out of the one piece and into the other, and, where the two lie on or
        hang along each other, off the face of the other one."""
        cloth, ties = self.cloth, self.cloth.ties
        into = cloth.inward(p)
        on = self.edge & cloth.border[ties.source]
        two = (ties.weight[:, :, None] * into[ties.corners]).sum(axis=1)
        along = np.where(on[:, None], _unit(two) - _unit(into[ties.source]), 0.0)
        normals = self.layers.normals(p)
        normal = _unit((ties.weight[:, :, None] * normals[ties.corners]).sum(axis=1))
        told = self.layers.told[cloth.piece[ties.source], cloth.piece[ties.corners[:, 0]]]
        side = np.sign(_dot(p[ties.source] - _target(ties, p), normal))
        side = np.where(told != 0, told, side)
        # Two edges in one sheet are beside each other, not on each other.
        flat = np.linalg.norm(along, axis=1) > 1.5
        way = _unit(along - np.where(flat, 0.0, side)[:, None] * normal)
        # From one part of the figure to the other, where the two ends lie on two.
        there = (ties.weight[:, :, None] * out[ties.corners]).sum(axis=1)
        way = np.where((_dot(out[ties.source], there) < -0.3)[:, None], _unit(out[ties.source] - there), way)
        many = 1.0 + np.bincount(self.one, minlength=len(way))[:, None]
        for _ in range(12):
            way = (way + np.stack([np.bincount(self.one, way[self.two, k], len(way)) for k in range(3)], axis=1)) / many
        clear = np.linalg.norm(way, axis=1) > 0.2
        self.way = np.where(clear[:, None], _unit(way), _unit(_target(ties, p) - p[ties.source]))

    def lack(self, p, slack=0.0):
        """How far each stitch is from its distance: the way its two ends share."""
        ties = self.cloth.ties
        gap = _target(ties, p) - p[ties.source]
        d = gap + np.maximum(0.6 * ties.keep - _dot(gap, self.way), 0.0)[:, None] * self.way
        long = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
        return gap - d * (np.clip(long, (1.0 - slack) * ties.keep, (1.0 + slack) * ties.keep) / long)[:, None]

    def pull(self, p, slack=0.0):
        """The two ends of each stitch to their distance, or to within *slack* of it,
        and the rows beside them to their own sides."""
        cloth, ties = self.cloth, self.cloth.ties
        p = _push_ends(cloth, p, ties.source, ties.corners, ties.weight, self.lack(p, slack))
        middle = 0.5 * (p[ties.source] + _target(ties, p))[self.tie]
        way = self.sign[:, None] * self.way[self.tie]
        deep = np.maximum(0.75 * ties.keep[self.tie] - _dot(p[self.row] - middle, way), 0.0)
        return p + 0.5 * cloth.add(self.row, deep[:, None] * way) / self.many * cloth.free[:, None]


def _whole_dot(a, b):
    return float((a * b).sum())


def _target(ties, p):
    return (ties.weight[:, :, None] * p[ties.corners]).sum(axis=1)


def _push_ends(cloth, p, source, corners, weight, move):
    """Move points by ``move`` against the points ``sum(weight * corners)``, the
    two sharing it, held ones taking none."""
    free = cloth.free
    lever = free[source] + (weight ** 2 * free[corners]).sum(axis=1)
    pull = move / np.maximum(lever, 1e-9)[:, None]
    index = np.concatenate([source, corners[:, 0], corners[:, 1], corners[:, 2]])
    value = np.concatenate([pull] + [-weight[:, k, None] * pull for k in range(3)])
    count = np.maximum(np.bincount(index, minlength=cloth.count), 1)[:, None]
    return p + cloth.add(index, value) / count * free[:, None]


def arrange(*args, **kwargs):
    """:func:`arrange_steps`, run to its end."""
    steps = arrange_steps(*args, **kwargs)
    while True:
        try:
            next(steps)
        except StopIteration as stop:
            return stop.value


def arrange_steps(pieces, ties, nearest, settings=None, order=None, crossings=None, split=None, close=None):
    """A generator that yields after each round how far it is, 0 to 1, and returns
    the places of *pieces* brought to a start, and a :class:`Report`.

    *nearest(points)* gives the nearest points on the figure and the ways out of
    it there, both ``(n, 3)``. *order* holds each piece's layer, inner ones lower,
    or None for one that keeps its order. *crossings(positions)* gives, for
    positions of all pieces, ``(vertices near the figure's crossings, vertices in
    crossings of cloth, number)``. *split(positions)* gives the triangles bent cloth
    has there, one for each of the flat cloth. *close(positions, triangles)* gives the
    pairs of them that are nearer than the solver takes, with a little to spare.
    """
    st = settings or Settings()
    cloth = _Cloth(pieces, ties)
    p = np.concatenate([np.asarray(q.points, dtype=np.float64) for q in pieces])
    home = p.copy()
    rep = Report()
    if crossings is not None and ties.welded is not None:
        meet = crossings

        def crossings(p):
            return meet(cloth.join(p))
    # A start that is one already stays.
    if crossings is not None and cloth.over_size(p, True) <= 0:
        shut = (np.linalg.norm(_target(ties, p) - p[ties.source], axis=1)
                <= 2.0 * max(ties.keep.max(initial=0.0), st.clearance))
        if shut.all() and not crossings(p)[2]:
            return [np.asarray(q.points, dtype=np.float64) for q in pieces], rep
    free = cloth.free[:, None]
    reach = max(6.0 * float(cloth.gap.max()), 2.0 * st.clearance, 0.5 * cloth.edge)
    room = np.maximum(st.clearance, cloth.offset[cloth.piece])
    least = np.maximum(0.3 * st.clearance, cloth.offset[cloth.piece])
    nearest = _way_out(nearest)
    _, out = nearest(p)
    layers = _Layers(cloth, p, out, 2.0 * reach, order or [None] * len(pieces))
    tied = np.full(cloth.count, -1)
    tied[ties.source] = ties.corners[np.arange(len(ties.source)), ties.weight.argmax(axis=1)] \
        if len(ties.source) else -1
    extra = np.zeros(cloth.count)
    # How much farther than its margin each vertex stays off the cloth it crossed.
    apart = np.zeros(cloth.count)
    stay = np.zeros((cloth.count, 1))
    still = np.zeros(cloth.count, bool)
    if crossings is not None:
        inside, pairs, _ = crossings(p)
        rep.tangled = pairs
        layers.keep_off_rims(p, 2.0 * reach, pairs)
        stay[np.isin(cloth.piece, _in_shape(cloth, p, ties, pairs, inside))] = st.stay
        rep.sound = bool(_well_laid(cloth, p, ties, pairs, inside, np.zeros(len(pieces), bool)).all())
        called = cloth.asked | np.array([k is not None for k in order or [None] * len(pieces)])
        well = _well_laid(cloth, p, ties, pairs, inside, called)
        still = well[cloth.piece] & ~cloth.held
        if well.all():
            # Laid with care already, waves and all: the solver shuts what is open. But
            # it takes no weld whose ends are apart.
            shut = np.where(cloth.held[:, None], p, cloth.join(p))
            rep.rounds = int(not np.array_equal(shut, p))
            return [shut[a:b] for a, b in zip(cloth.base[:-1], cloth.base[1:])], rep
        # A garment that lies as it shall keeps its place and its waves, and the others
        # are laid against it. Only where that does not come out clean may it give way.
        cloth.smooth[still] = 0.0
    stay = stay * free
    # Such a piece keeps the waves it hangs in.
    lain = np.where(stay > 0, cloth.dents(p)[0], 0.0)
    # How short each triangle may be pressed.
    short = np.full(len(cloth.cut), st.give)
    # How much each vertex is evened out for lying at a crease.
    crease = np.zeros((cloth.count, 1))
    before = p.copy()
    state = {"area": 1.0, "slack": 0.0, "fair": 0.0, "far": 0}
    seams = _Seams(cloth, layers) if len(ties.source) else None
    body = _Figure(cloth, nearest, p, room, least, reach)

    def look(p, turn=0):
        """See what is near, unless nothing has moved much since the last time."""
        if turn % st.look and np.abs(p - state["seen"]).max() < 0.4 * reach:
            return
        state["seen"] = p
        body.follow(p)
        state["over"] = layers.contacts(p, reach, tied, state.get("through"))
        if state.get("melt") is not None:
            i, t = state["over"][:2]
            soft = state["melt"] > 0
            keep = ~((cloth.piece[i] == cloth.owner[t]) & soft[i] & soft[cloth.tri[t]].any(axis=1))
            state["over"] = tuple(x[keep] for x in state["over"])
        if state.get("undone") is not None:
            i, t = state["over"][:2]
            keep = ~(state["undone"][i] & state["undone"][cloth.tri[t]].any(axis=1))
            state["over"] = tuple(x[keep] for x in state["over"])
        i, t = state["over"][:2]
        # Cloth in contact takes none of its way along, or the contacts would feed it.
        loose = free.copy()
        loose[i] = 0.0
        loose[cloth.tri[t].ravel()] = 0.0
        state["loose"] = loose
        state["glide"] = state.get("glide", loose) * loose
        if seams is not None:
            seams.look(p, body.out)

    def pressed(new):
        """The contacts of cloth with cloth that *new* has too close: what of them,
        their ways out and how far."""
        i, t, w, side, margin, _ = state["over"]
        c = new[cloth.tri[t]]
        n = _unit(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])) * side[:, None]
        deep = margin + np.maximum(np.maximum(extra[i], 0), apart[i]) - _dot(new[i] - (w[:, :, None] * c).sum(axis=1), n)
        hit = deep > 0
        return i[hit], cloth.tri[t[hit]], w[hit], n[hit], deep[hit]

    def walls(new):
        """The same, and what is in the figure, for the step over the whole cloth."""
        i, corners, w, n, deep = pressed(new)
        out = body.push(new, extra)
        on = np.flatnonzero(out != 0)
        return ((np.concatenate([i[:, None], corners], axis=1),
                 np.concatenate([np.ones((len(i), 1)), -w], axis=1), n, deep),
                (on[:, None], np.ones((len(on), 1)), body.out[on], out[on]))

    def step(p, before, low, high, even, momentum):
        ahead = p + momentum * (p - before) * state["glide"]
        if state["far"]:
            ahead = state["weight"].down(ahead)
        way, worst = cloth.to_size(ahead, low, high, state["slack"] > 0, state["far"],
                                   seams.lack(ahead, state["slack"]) if state["far"] and seams is not None else None,
                                   (state["hold"], state["place"] - ahead) if state["far"] else None,
                                   walls(ahead) if state["far"] else ())
        new = ahead + (1.0 if state["far"] else 1.5) * way * free
        new = new + stay * (home - new)
        even = np.maximum(even, crease)
        smooth, melt = cloth.smooth, state.get("melt")
        if melt is not None:
            even = np.maximum(even, st.even * melt[:, None])
            # A fold that has gone through itself is let go there, or nothing opens it.
            smooth = np.maximum(smooth, melt)
        if even.any():
            # Along the cloth too: that is what spreads a part that starts crowded.
            new = new + even * smooth[:, None] * cloth.uneven(new) * free
        if state["fair"]:
            deep, normal = cloth.dents(new)
            new = new + state["fair"] * cloth.smooth[:, None] * (deep - lain) * normal * free
        if len(cloth.fold):
            new = new + cloth.keep_folds(new, st.fold) * (free if melt is None else free * (1.0 - melt[:, None]))
        if len(state.get("sharp", ())):
            new = new + cloth.unfold(new, state["sharp"]) * free
        if seams is not None:
            new = seams.pull(new, state["slack"])
        i, corners, w, n, deep = pressed(new)
        if len(i):
            new = _push_ends(cloth, new, i, corners, w, deep[:, None] * n)
        if state.get("through") is not None:
            new = state["through"].slide(cloth, new)
        new = new + body.push(new, extra)[:, None] * body.out * free
        new = cloth.join(new)
        # No farther than what was looked at reaches: nothing jumps through.
        move = new - p
        long = np.linalg.norm(move, axis=1)
        new = p + move * (np.minimum(1.0, 0.1 * reach / np.maximum(long, 1e-12)) * state["area"])[:, None]
        # What turns back does not go on.
        state["glide"] = state["loose"] * (_dot(new - p, p - before) >= 0)[:, None]
        return new, worst

    def part(p, inside, pairs, calm=None):
        """Have what crosses at *p* go back in the next rounds. The pairs *calm* names
        only get room, and nothing there is turned round."""
        extra[inside] += st.lift
        crossed = np.unique(cloth.tri[pairs])
        apart[crossed] = np.minimum(apart[crossed] + 0.5 * st.lift, 0.5 * st.clearance)
        turned = pairs if calm is None else pairs[~calm]
        state["through"] = _Through(cloth, p, turned) if len(turned) else None
        # Cloth that crosses itself would hold itself there: it may pass through itself
        # round the place, and is evened out, for a smooth patch does not cross itself.
        own = pairs[cloth.owner[pairs[:, 0]] == cloth.owner[pairs[:, 1]]]
        state["melt"] = _around(cloth, cloth.tri[own].ravel(), 1) if len(own) else None

    cloth.free[still] = 0.0
    # First everything finds its place.
    for turn in range(st.rounds):
        look(p, turn)
        yield 0.7 * turn / st.rounds
        if crossings is not None and turn > 0.25 * st.rounds and turn % st.check == 0:
            inside, pairs, count = crossings(p)
            if not count:
                break
            extra[inside] += st.lift
        # Less and less evened out: that lets the cloth settle.
        even = st.even * max(1.0 - turn / (0.9 * st.rounds), 0.0)
        (p, rep.stretch), before = step(p, before, st.give + (0.97 - st.give) * max(1.0 - 2.0 * turn / st.rounds, 0.0), 1.0, even, st.momentum), p
        rep.rounds += 1
    # Then in turns: what has gone through goes back, and with nothing crossing, what is
    # over its size gives way. All of the cloth moves, for as long as that helps. What
    # still crosses then is taken place by place: only the cloth round a place moves,
    # each place keeps its own best, and one that gets no better is tried again with
    # more of the cloth round it. So what is in order stays in order.
    best = None
    for _ in range(st.cycles if crossings is not None else 0):
        since, mark, free_run, idle = 0, 0.0, False, 0
        for turn in range(st.most_repairs):
            inside, pairs, count = crossings(p)
            over = cloth.over_size(p)
            now = (count, *cloth.excess(p))
            idle += 1
            if best is None or count < best[0] or not count:
                idle = 0
            if best is None or now < least_bad:
                # Hardly better is no reason to go on.
                if best is None or now[:2] < least_bad[:2] or now[2] < 0.98 * mark:
                    since, mark = 0, now[2]
                least_bad = now
                best = (count, over, p, inside, pairs)
            if (not count and over <= 0 and np.median(short) > st.short - 0.01) \
                    or since >= st.repairs or idle >= st.idle:
                break
            since += 1
            rep.repairs += 1
            if not count:
                stay *= 0.7
            crossed = np.unique(cloth.tri[pairs])
            crease *= 0.7
            crease[cloth.creases(p, _TURN).ravel()] = st.even
            near = np.zeros(cloth.count, bool)
            near[crossed] = near[inside] = True
            for _ in range(3):
                near[cloth.edges[near[cloth.edges].any(axis=1)]] = True
            if not count:
                short += 0.2 * (st.short - short)
            near = near[cloth.cut].any(axis=1)
            short[near] = np.minimum(short[near], st.give if best[0] else st.give_later)
            # Little, and less again where it no longer crosses: a seam there holds the
            # same cloth close, and its edge would curl.
            apart *= 0.7
            part(p, inside, pairs)
            if count or not free_run:
                before = p
            free_run = not count
            done = min(max(since / st.repairs, turn / st.most_repairs), 1.0)
            yield 0.7 + 0.3 * done
            for k in range(st.repair_rounds):
                # What has gone back is not to be turned again.
                if not k or not count:
                    look(p, k)
                elif np.abs(p - state["seen"]).max() >= 0.4 * reach:
                    break
                even = st.repair_even * max(1.0 - turn / st.repairs, 0.0) \
                    if count else st.size_even * max(1.0 - 2.0 * k / st.repair_rounds, 0.0)
                (p, rep.stretch), before = step(p, before, short, 1.0, even, 0.0 if count else st.size_momentum), p
                rep.rounds += 1
                yield 0.7 + 0.3 * done
        if not best[0]:
            break
        cloth.free[still] = 1.0
        _, _, p, inside, pairs = best
        count = best[0]
        level = np.zeros(cloth.count, np.int64)
        off = extra.copy()
        for turn in range(st.most_places):
            if not count:
                break
            crossed = np.unique(np.concatenate([cloth.tri[pairs].ravel(), inside]))
            if level[crossed].max() >= st.tries:
                break
            area = np.zeros(cloth.count)
            for k in np.unique(level[crossed]):
                area = np.maximum(area, _around(cloth, crossed[level[crossed] == k], st.near * 2 ** (int(k) // 2)))
            place = _places(cloth, area > 0, pairs)

            def tally(inside, pairs):
                """How much crosses at each place."""
                at = cloth.tri[pairs].reshape(-1, 6)
                at = at[np.arange(len(at)), (area[at] > 0).argmax(axis=1)]
                return np.bincount(place[np.concatenate([at, inside])], minlength=cloth.count)

            least_at = first = tally(inside, pairs)
            kept, start = p.copy(), p
            extra[:], apart[:], crease[:] = off, 0.0, 0.0
            for k in range(st.repair_turns):
                rep.repairs += 1
                state["area"] = area * (least_at[place] > 0)
                crease *= 0.7
                crease[cloth.creases(p, _TURN).ravel()] = st.even
                calm = level[cloth.tri[pairs[:, 0], 0]] % 2 == 1
                part(p, inside, pairs, calm)
                before = p
                for j in range(st.repair_rounds):
                    look(p, j)
                    (p, rep.stretch), before = step(p, before, st.give, 1.0, st.repair_even, 0.0), p
                    rep.rounds += 1
                    yield 0.7 + 0.3 * min(turn / st.repairs, 1.0)
                inside, pairs, count = crossings(p)
                now = tally(inside, pairs)
                better = now < least_at
                kept[better[place]] = p[better[place]]
                least_at = np.minimum(least_at, now)
                if not least_at.any():
                    break
            inside, pairs, count = crossings(kept)
            if count > first.sum():
                # Two places got in each other's way.
                kept = start
                inside, pairs, count = crossings(kept)
                least_at = first
            p = kept
            level = np.where((area > 0) & (least_at < first)[place], 0, level + (area > 0))
        state["area"], state["through"], state["melt"] = 1.0, None, None
        extra[:], apart[:], crease[:] = off, 0.0, 0.0
        got_better = count < best[0]
        if got_better:
            best = (count, cloth.over_size(p), p, inside, pairs)
            least_bad = (count, *cloth.excess(p))
        if not count or not got_better:
            break
    state["area"] = 1.0
    if best is not None and not best[0]:
        # Nothing crosses. What stopped the search may still be crumpled: it is evened out
        # once more, and that is taken where it is as clean, or, on a figure the
        # cloth is too small for, hardly longer.
        p = before = best[2]
        if split is not None:
            # From here on it is measured as the solver will, on the bent cloth's triangles.
            cloth.measure(split(p))
            short = np.full(len(cloth.cut), float(np.median(short)))
            best = (best[0], cloth.over_size(p), *best[2:])
            least_bad = (best[0], *cloth.excess(p))
        state["through"] = state["melt"] = None
        extra[:] = 0.0
        apart[:] = 0.0
        crease[:] = 0.0
        crease[cloth.creases(p, _TURN).ravel()] = st.even
        for k in range(st.settle):
            look(p, k)
            even = st.even * max(1.0 - 1.5 * k / st.settle, 0.0)
            (p, _), before = step(p, before, short, 1.0, even, 0.0), p
            rep.rounds += 1
            yield 1.0
        inside, pairs, count = crossings(p)
        over = cloth.over_size(p)
        now = (count, *cloth.excess(p))
        if not count and now[1] <= least_bad[1] and now[2] <= 1.05 * least_bad[2]:
            best = (count, over, p, inside, pairs)
        def open_seams(p):
            return np.abs(np.linalg.norm(_target(ties, p) - p[ties.source], axis=1) - ties.keep).max(initial=0.0)

        keep = max(ties.keep.max(initial=0.0), st.clearance)
        shut = max(open_seams(best[2]), keep)

        def left(p, over):
            """What is still wrong with a pose nothing crosses in, the worst first."""
            gap = open_seams(p)
            hard, size = cloth.excess(p)
            return (gap > shut, over > 0, hard, size + _DENT * cloth.dented(p), gap > 0.5 * keep)

        def rank(wrong):
            """The same as one can weigh against another: a few sharp places more are no
            reason to leave all of the cloth stretched."""
            gap, over, hard, size, wide = wrong
            return gap, over, _HARD * hard + size, wide

        def no_longer(p):
            """Whether *p* has no torn triangle longer than the longest of the best."""
            return cloth.strain(p)[:, 0].max() <= max(_TORN, cloth.strain(best[2])[:, 0].max())

        least = left(best[2], best[1])
        if any(least[:3]) or least[4] or np.median(cloth.strain(best[2])[:, 1]) < _SHORT:
            # A few spots of cloth that fits, or all of one that is too small, or cloth
            # that is still pressed short. With a little room for the first and none
            # for the second it goes on settling.
            tight = (cloth.strain(best[2])[:, 0] > cloth.most).mean() >= _TIGHT
            low, swing = st.short, st.momentum
            # Where cloth that fits is long at the corner of two seams, they give way.
            state["slack"] = 0.0 if tight else st.slack
            state["fair"], state["far"] = st.fair, st.far
            state["weight"] = _Weight(cloth, best[2], st.climb)
            # What lay as it shall from the start does not wander off as a whole.
            state["hold"], state["place"] = np.where(stay > 0, st.hold, 0.0), best[2]
            p = before = best[2]
            crease[:] = 0.0
            starts = best if cloth.can_start(best[2]) else None
            # Last the spots no solve starts from, by themselves, so that what crosses
            # elsewhere does not send them back.
            for order_of in (rank, tuple):
                whole = np.ones(cloth.count)
                if order_of is tuple:
                    if cloth.can_start(best[2]):
                        break
                    whole = np.minimum(2.0 * _around(cloth, cloth.tri[cloth.torn(best[2])].ravel(), _SPOT), 1.0)
                    p = before = best[2]
                    extra[:] = apart[:] = crease[:] = 0.0
                    state["through"] = state["melt"] = None
                    if split is not None:
                        cloth.measure(split(p))
                idle, mark, count, freed = 0, np.full(2, np.inf), 0, False
                across, area = 0, whole
                state["area"] = area
                for turn in range(st.polish):
                    # Two ends that lie across each other, hooked, come straight only
                    # through each other. Often the place is clean right then, and that
                    # counts: once the layers keep apart again, they may push each other
                    # across. What still crosses is parted after.
                    undone = order_of is tuple and (turn < _UNDONE or not freed and turn < _UNDONE_MOST)
                    state["undone"] = whole > 0 if undone else None
                    crease *= 0.5
                    state["sharp"] = cloth.creases(p, 0.0)
                    crease[state["sharp"].ravel()] = st.even
                    for k in range(st.repair_rounds):
                        look(p, k)
                        (p, _), before = step(p, before, low, 1.0, 0.0, 0.0 if count else swing), p
                        rep.rounds += 1
                        yield 1.0
                    inside, pairs, count = crossings(p)
                    if split is not None:
                        cloth.measure(split(p))
                    over = cloth.over_size(p)
                    now = left(p, over)
                    apart *= 0.7
                    state["through"] = state["melt"] = None
                    freed |= not count
                    if undone and count:
                        before = p
                        continue
                    if count:
                        # What it brought across goes back, without a swing, and it goes on.
                        across += 1
                        if across < st.across:
                            part(p, inside, pairs)
                            before = p
                            continue
                        # It does not: on from the best so far, but for the cloth there. What
                        # the rest of the cloth has gained meanwhile is kept, where it can be.
                        there = np.concatenate([cloth.tri[pairs].ravel(), inside])
                        area = np.minimum(area, 1.0 - _around(cloth, there, 2))
                        gained, p = p, best[2]
                        for rings in _MIXED:
                            old = np.minimum(2.0 * _around(cloth, there, rings), 1.0)[:, None]
                            mixed = cloth.join(old * best[2] + (1.0 - old) * gained)
                            inside, pairs, count = crossings(mixed)
                            yield 1.0
                            if count:
                                continue
                            if split is not None:
                                cloth.measure(split(mixed))
                            over = cloth.over_size(mixed)
                            now = left(mixed, over)
                            if order_of(now) < order_of(least) and (order_of is rank or no_longer(mixed)):
                                p, idle = mixed, -1
                                least, best = now, (0, over, p, inside, pairs)
                                starts = best if cloth.can_start(p) and not now[0] else starts
                            break
                        before = p
                        extra[:] = apart[:] = 0.0
                        across, count, idle = 0, 0, idle + 1
                        if order_of is tuple:
                            break
                        state["area"] = area
                        if split is not None:
                            cloth.measure(split(p))
                        if idle >= st.stuck:
                            break
                        continue
                    across = 0
                    area = np.minimum(area + 0.1, whole)
                    state["area"] = area
                    if order_of(now) < order_of(least) and (order_of is rank or no_longer(p)):
                        least, best = now, (count, over, p, inside, pairs)
                        starts = best if cloth.can_start(p) and not now[0] else starts
                    # As long as either what is long or what is short gets less.
                    long, wide = cloth.strain(p).T
                    off = np.array([np.maximum(long - cloth.most, 0.0).sum(), np.maximum(_SHORT - wide, 0.0).sum()])
                    idle = 0 if (off < 0.99 * mark).any() else idle + 1
                    mark = np.minimum(mark, off)
                    if idle >= st.stuck or (not count and not any(now[:3]) and not now[4]
                                            and np.median(cloth.strain(p)[:, 1]) >= _SHORT - 0.005):
                        break
            state["undone"] = None
            if starts is not None and not cloth.can_start(best[2]):
                best = starts
    if best is not None and not best[0] and close is not None:
        # The points above keep off the cloth beside them, and two edges can still end
        # too close where it is sharply bent.
        p = cloth.join(best[2])
        for _ in range(_ROOM_LOOKS):
            tri = cloth.tri if split is None else split(p)
            pairs = close(p, tri)
            yield 1.0
            if not pairs.shape[1]:
                break
            p = _give_room(cloth, p, tri, pairs)
        inside, pairs, count = crossings(p)
        if not count:
            best = (count, cloth.over_size(p), p, inside, pairs)
    if best is not None:
        rep.crossing, rep.over, p, rep.inside, rep.pairs = best
    if not np.isfinite(p).all():
        raise FloatingPointError("the arranged cloth has points at no place")
    p = np.where(cloth.held[:, None], home, cloth.join(p, True))
    if split is not None:
        cloth.measure(split(p))
    rep.large, rep.longest = cloth.large(p)
    rep.spots = cloth.spots(p)
    return [p[a:b] for a, b in zip(cloth.base[:-1], cloth.base[1:])], rep
