# File: finished.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The finished view of a sewn garment, as plain arrays: which vertices a seam
# makes one point, and which corners of the cut stay corners. No bpy here.

import numpy as np


# Of a side that gives way: with no other side there, it still says where it is.
LEAST_SHARE = 1e-4


def boundary(edges, loop_edges, loop_points):
    """``(edges, steps)``: the edges (as sorted vertex pairs) that exactly one
    face uses, and the same as steps ``(from, to)`` in the order that face goes
    round. *loop_edges*, *loop_points*: the edge and the vertex of each face
    corner."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    loop_edges = np.asarray(loop_edges, dtype=np.int64)
    once = np.bincount(loop_edges, minlength=len(edges))[loop_edges] == 1
    start = np.asarray(loop_points, dtype=np.int64)[once]
    ends = edges[loop_edges[once]]
    stop = ends.sum(axis=1) - start
    return ({(int(min(e)), int(max(e))) for e in ends}, set(zip(start.tolist(), stop.tolist())))


def run_way(chain, steps) -> int:
    """1 when the faces beside the run *chain* mostly go round along it, -1
    when against it. *steps*: of ``boundary``."""
    along = sum((a, b) in steps for a, b in zip(chain, chain[1:]))
    return 1 if 2 * along >= len(chain) - 1 else -1


def connected(pairs, names) -> list:
    """The names tied to any of *names* by the *pairs*, through others too, in
    the order the pairs give; every name of the pairs when none of *names* is
    in them."""
    every = list(dict.fromkeys(name for pair in pairs for name in pair))
    found = set(names) & set(every)
    if not found:
        return every
    beside = {name: [] for name in every}
    for a, b in pairs:
        beside[a].append(b)
        beside[b].append(a)
    reached = list(found)
    while reached:
        new = [name for name in beside[reached.pop()] if name not in found]
        found.update(new)
        reached += new
    return [name for name in every if name in found]


def inside_out(sizes, facing) -> set:
    """The pieces to turn so that cloth has one outside across its seams, or
    the light would break at the seam. *sizes*: ``{piece: faces}``; *facing*:
    ``(piece, piece, same)`` for each seam, whether the two show the same side
    there. Of what is sewn together the smaller part is turned."""
    beside = {}
    for a, b, same in facing:
        if a != b:
            beside.setdefault(a, []).append((b, same))
            beside.setdefault(b, []).append((a, same))
    side, out = {}, set()
    for first in sizes:
        if first in side:
            continue
        side[first], reached = True, [first]
        for name in reached:
            for other, same in beside.get(name, ()):
                if other not in side:
                    side[other] = side[name] == same
                    reached.append(other)
        parts = [{n for n in reached if side[n] is way} for way in (False, True)]
        out |= min(parts, key=lambda part: sum(sizes[n] for n in part))
    return out


def on_cut_edge(chain, boundary) -> bool:
    """Whether every step of the run *chain* lies on the cut edge of its piece.
    A pocket's line on the face of the cloth does not: what is sewn there
    stays a layer of its own."""
    return len(chain) > 1 and all((min(a, b), max(a, b)) in boundary for a, b in zip(chain, chain[1:]))


def partners(source, segment, t, points_b) -> list:
    """``(i, j, slack)``: the chain positions that meet when a seam closes,
    from its ties (``seam.match``), and how far apart along the seam they are
    then. Every vertex of both runs has a partner, also where one run has more
    of them, so the closed seam has no gap. *points_b*: side B on the cut."""
    points_b = np.asarray(points_b, dtype=np.float64)
    count_b = len(points_b)
    steps = np.linalg.norm(np.diff(points_b, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(steps)])
    at = np.asarray(segment, dtype=np.float64) + np.asarray(t, dtype=np.float64)
    source = [int(i) for i in source]
    out = [(i, min(int(np.floor(x + 0.5)), count_b - 1)) for i, x in zip(source, at)]
    met = {j for _i, j in out}
    out += [(source[int(np.abs(at - j).argmin())], j) for j in range(count_b) if j not in met]
    tied = dict(zip(source, np.interp(at, np.arange(count_b), along)))
    return [(i, j, float(abs(tied[i] - along[j]))) for i, j in out]


def tie_table(counts, ties, points):
    """Where the pleated edges go, per vertex of the view. *counts*:
    ``{piece: vertices}`` in the order the vertices are numbered; *ties*:
    ``((piece, vertex), (piece, c), (piece, d), t, layers)``, the vertex to the
    point ``t`` of the way along the edge ``(c, d)`` of the band; *points*:
    what :func:`seam_points` returns. Returns ``(c, d, t, layers)``, one entry
    per vertex, ``c`` -1 where no tie moves it.

    What the other seams join to a tied vertex goes with it, the band's own
    vertices excepted: the band does not move."""
    start, at = {}, 0
    for name, n in counts.items():
        start[name] = at
        at += n
    ends = np.full((2, at), -1, dtype=np.int32)
    along = np.zeros(at, dtype=np.float32)
    over = np.ones(at, dtype=np.float32)
    bands = {c[0] for _v, c, _d, _t, _n in ties}
    joined = {}
    for name, (ids, _slack) in points.items():
        for i in np.flatnonzero(ids > 0).tolist():
            joined.setdefault(int(ids[i]), []).append((name, i))
    for (name, i), (band, c), (_band, d), t, layers in ties:
        point = int(points[name][0][i])
        for other, j in [(name, i)] + joined.get(point, []):
            k = start[other] + j
            if ends[0, k] >= 0 or (other in bands and other != name):
                continue
            ends[0, k], ends[1, k] = start[band] + c, start[band] + d
            along[k], over[k] = t, layers
    return ends[0], ends[1], along, over


def seam_points(counts, pairs) -> dict:
    """Number the points the seams make. *counts*: ``{piece: vertices}``;
    *pairs*: ``((piece, vertex), (piece, vertex), slack)`` that meet. Returns
    ``{piece: (number, slack)}``, two arrays: 0 for a vertex on no seam, the
    same number for all vertices of one point, and how far those may still be
    apart in a closed seam."""
    parent = {}

    def find(k):
        while parent.setdefault(k, k) != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for p, q, _slack in pairs:
        parent[find(p)] = find(q)
    loose, number = {}, {}
    for p, _q, slack in pairs:
        loose[find(p)] = loose.get(find(p), 0.0) + slack
    out = {name: (np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.float32)) for name, n in counts.items()}
    for name, i in list(parent):
        root = find((name, i))
        out[name][0][i] = number.setdefault(root, len(number) + 1)
        out[name][1][i] = loose[root]
    return out


def caught_layers(points, folded, joints) -> set:
    """Those of the *folded* pieces that are caught in a seam of others, as a
    flap is: where they are sewn, two others are joined already. They lie on that
    seam as a layer of their own, as three layers have no one side out. Folded
    pieces sewn to each other go together. *points*: the seam points by piece;
    *joints*: the pieces of each seam."""
    others = np.concatenate([np.zeros(0, dtype=np.int64)] + [ids[ids > 0] for n, ids in points.items() if n not in folded])
    count = np.bincount(others, minlength=1 + max((int(ids.max(initial=0)) for ids in points.values()), default=0))
    out, left = set(), set(folded)
    while left:
        group, reached = set(), [left.pop()]
        while reached:
            name = reached.pop()
            group.add(name)
            near = {n for pair in joints if name in pair for n in pair} & left
            left -= near
            reached += near
        met = count[np.unique(np.concatenate([points[n][points[n] > 0] for n in group]))]
        if 2 * int((met > 1).sum()) > int((met > 0).sum()) > 0:
            out |= group
    return out


def seam_numbers(points, runs) -> dict:
    """The number of the seam each vertex is on, from 1, by piece; 0 off the
    seams and where two meet. *points* are the seam points of :func:`seam_points`
    by piece, *runs* the two ``(piece, vertices)`` of each seam."""
    at = {}
    for number, sides in enumerate(runs, 1):
        for name, run in sides:
            for point in points[name][run].tolist():
                at[point] = number if at.get(point, number) == number else 0
    at[0] = 0
    number = np.zeros(1 + max([*at, *(int(ids.max(initial=0)) for ids in points.values())]), dtype=np.int32)
    number[list(at)] = list(at.values())
    return {name: number[ids] for name, ids in points.items()}


def seam_ends(points, runs) -> dict:
    """Whether at each vertex one seam ends and no other goes on, by piece. *points*
    and *runs* as for :func:`seam_numbers`. The two sides of a dart end at one vertex."""
    met = {}
    for (name, run), _other in runs:
        along = points[name][run].tolist()
        for k, point in enumerate(along):
            met[point] = met.get(point, 0) + (1 if k in (0, len(along) - 1) else 2)
    alone = np.array([point for point, count in met.items() if count == 1 and point], dtype=np.int64)
    return {name: np.isin(ids, alone) for name, ids in points.items()}


def shares(flat_a, flat_b) -> tuple:
    """How much each side of a seam says about where it closes. Equal runs meet
    halfway. A run that is gathered or eased into a shorter one is wavy at the
    seam, and gives way to it: from 5 percent more length on, and wholly at 25
    percent."""
    a, b = (float(np.linalg.norm(np.diff(np.asarray(f, dtype=np.float64), axis=0), axis=1).sum())
            for f in (flat_a, flat_b))
    if min(a, b) <= 0.0:
        return 1.0, 1.0
    t = min(max((max(a, b) / min(a, b) - 1.05) / 0.2, 0.0), 1.0)
    long = max(1.0 - t * t * (3.0 - 2.0 * t), LEAST_SHARE)
    return (long, 1.0) if a > b else (1.0, long)


FAR = 1.0       # metres: no seam or edge anywhere near
# In metres along an edge: how soon a turned edge goes from one side to the other.
CHANGES = 0.03


# Points that share one choice of candidate edges in ``_to_lines``.
_CELL_POINTS = 64
# Fewer edges than this cost less to measure than the points to sort into cells.
_FEW = 24


def _cells(points):
    """The rows of *points* split into groups that lie close together."""
    low = points.min(axis=0)
    wide = float((points.max(axis=0) - low).max())
    size = wide / max(1.0, np.ceil(np.sqrt(len(points) / _CELL_POINTS))) or 1.0
    at = np.floor((points - low) / size).astype(np.int64)
    order = np.lexsort(at.T)
    return np.split(order, np.flatnonzero((np.diff(at[order], axis=0) != 0).any(axis=1)) + 1)


def _to_lines(flat, islands, edges, cap=FAR):
    """The distance of every point of *flat* to the nearest of its own edges
    *edges* (vertex pairs), over the same cloth: *islands* numbers the parts.

    The points are taken a cell at a time, and measured only against the edges
    that can be the nearest to one of them, so the cost does not grow with the
    points times all the edges. A point *cap* or farther from every edge gets
    some value that is no less than *cap*."""
    best = np.full(len(flat), FAR)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    for part in np.unique(islands[edges[:, 0]]) if len(edges) else ():
        mine = np.flatnonzero(islands == part)
        a, b = (flat[edges[islands[edges[:, 0]] == part, k]] for k in (0, 1))
        way = b - a
        size = np.maximum((way * way).sum(axis=1), 1e-30)
        middle, half = 0.5 * (a + b), 0.5 * np.sqrt((way * way).sum(axis=1))
        # A row for each axis from here on: numpy is many times faster along
        # long rows than over the two or three numbers of one point.
        places, a, way, middle = flat.T, a.T, way.T, middle.T
        cells = (_cells(flat[mine]) if len(size) > _FEW else (slice(None),)) if len(mine) else ()
        for cell in cells:
            some = mine[cell]
            points = places[:, some]
            low, high = points.min(axis=1), points.max(axis=1)
            reach = 0.5 * np.linalg.norm(high - low)
            apart = _length(middle - (0.5 * (low + high))[:, None])
            # No point of the cell is farther from its nearest edge than this.
            within = min((apart.min() + reach) * (1.0 + 1e-6) + 1e-12, cap)
            near = np.flatnonzero(apart - half - reach <= within)
            if not len(near):
                continue
            from_, along, long = a[:, near], way[:, near], size[near]
            parts = len(some) * len(near) // 1_000_000 + 1
            for few in np.array_split(some, parts) if parts > 1 else (some,):
                off = [p[few][:, None] - q for p, q in zip(places, from_)]
                t = np.clip(_dot(off, along) / long, 0.0, 1.0)
                best[few] = np.minimum(best[few], _length([o - t * w for o, w in zip(off, along)]).min(axis=1))
    return best


def _dot(left, right):
    """The dot products of vectors given as one array for each axis."""
    total = left[0] * right[0]
    for a, b in zip(left[1:], right[1:]):
        total += a * b
    return total


def _length(axes):
    return np.sqrt(_dot(axes, axes))


def _joined(edges, count) -> np.ndarray:
    """The part each of *count* points is in when *edges* (vertex pairs) join
    them, as the lowest point of it."""
    label, edges = np.arange(count), np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    while True:
        new = label.copy()
        np.minimum.at(new, edges.ravel(), np.repeat(label[edges].min(axis=1), 2))
        new = new[new]
        if (new == label).all():
            return label
        label = new


def along_edges(flat, tri, islands, edges, painted, value, reach=6.0) -> np.ndarray:
    """*value*, a painted group evened out, made to end at one distance from the
    cut *edges* (vertex pairs) wherever *painted* ends beside them, as the edge
    of a facing or a hem does. A painted patch goes with one connected cut edge,
    the one it covers the longest run of, so a buttonhole or an eyelet in it is
    not its edge. Where it ends at no steady distance within *reach* mean edges,
    *value* stays."""
    from .numpy_mesh_utils import unique_pairs

    flat, on = np.asarray(flat, dtype=np.float64), np.asarray(painted) > 0.5
    sides = unique_pairs(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1))
    ends = sides[on[sides[:, 0]] != on[sides[:, 1]]]
    if not len(ends) or not len(edges):
        return value
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    patch, line = _joined(sides[on[sides].all(axis=1)], len(flat)), _joined(edges, len(flat))[edges[:, 0]]
    owner = patch[np.where(on[ends[:, 0]], ends[:, 0], ends[:, 1])]
    size = np.linalg.norm(flat[edges[:, 0]] - flat[edges[:, 1]], axis=1)
    mean = np.linalg.norm(flat[sides[:, 0]] - flat[sides[:, 1]], axis=1).mean()
    where, out = flat[ends].mean(axis=1), np.array(value, dtype=np.float64)
    for part in np.unique(islands[ends[:, 0]]):
        mine, some = np.flatnonzero(islands == part), np.flatnonzero(islands[ends[:, 0]] == part)
        far, there, inward = {}, np.zeros(len(some)), np.zeros(len(some))
        for one in np.unique(owner[some]):
            covered = on[edges].all(axis=1) & (patch[edges[:, 0]] == one)
            if covered.any():
                names, at = np.unique(line[covered], return_inverse=True)
                its = names[np.bincount(at, weights=size[covered]).argmax()]
                far[one] = _to_lines(flat, islands, edges[line == its])
                k = owner[some] == one
                a, b = ends[some[k]].T
                there[k] = 0.5 * (far[one][a] + far[one][b])
                inward[k] = np.where(on[a], 1.0, -1.0) * (far[one][b] - far[one][a])
        for few in np.array_split(mine, len(mine) * len(some) // 1_000_000 + 1):
            away = ((flat[few][:, None] - where[some]) ** 2).sum(axis=2)
            nearest, near = owner[some][away.argmin(axis=1)], np.sqrt(away.min(axis=1)) / mean
            for one, off in far.items():
                rows, k = nearest == one, owner[some] == one
                if not rows.any():
                    continue
                # The nearest end counts wherever it is, so no weight is lost far off.
                w = np.exp((away[rows].min(axis=1, keepdims=True) - away[rows][:, k]) / (2.0 * (0.5 * reach * mean) ** 2))
                w /= w.sum(axis=1, keepdims=True)
                level = w @ there[k]
                uneven = np.sqrt(np.maximum(w @ there[k] ** 2 - level ** 2, 0.0)) / mean
                steady = np.clip((0.9 - uneven) / 0.3, 0.0, 1.0) * np.clip((reach - near[rows]) / 2.0, 0.0, 1.0)
                side = np.sign(w @ inward[k])       # painted between the edge and here, or beyond
                to = 0.5 + side * (level - off[few[rows]]) / (4.0 * mean)
                out[few[rows]] += steady * (np.clip(to, 0.0, 1.0) - out[few[rows]])
    return out


def turned(flat, islands, edges, wide, layers, to_lines=None) -> tuple:
    """What the turned edges *edges* (vertex pairs) make of each point of *flat*:
    how far it is from the nearest, and the width and the layers of that one, and
    to which side the cloth is turned there: 1 to the inside, -1 where the piece
    is turned over. *wide* and *layers* are theirs, edge by edge, the layers below
    zero where it is turned over. Where a run turned to one side goes on to the other,
    as at the break of a lapel, the side changes evenly over ``CHANGES`` of cloth.
    *to_lines*: what stands in for :func:`_to_lines`, as one that keeps what it measured."""
    to_lines = to_lines or _to_lines
    far, width, count = np.full(len(flat), FAR), np.zeros(len(flat)), np.ones(len(flat))
    kinds = np.round(np.stack([wide, layers], axis=1), 6)
    for kind in np.unique(kinds, axis=0):
        off = to_lines(np.asarray(flat, dtype=np.float64), islands, edges[(kinds == kind).all(axis=1)])
        nearer = off < far
        far[nearer], width[nearer], count[nearer] = off[nearer], kind[0], kind[1]
    side, over = np.where(count < 0.0, -1.0, 1.0), layers < 0.0
    runs = [_joined(edges[kind], len(flat)) for kind in (over, ~over)]
    for v in np.intersect1d(edges[over], edges[~over]).tolist():
        # How much nearer the one run is than the other tells how far along it is.
        to_over, to_in = (to_lines(np.asarray(flat, dtype=np.float64), islands, edges[kind & (run[edges[:, 0]] == run[v])])
                          for kind, run in ((over, runs[0]), (~over, runs[1])))
        here = np.minimum(to_over, to_in) <= far + 1e-9
        side[here] = np.clip(2.0 * (to_over - to_in)[here] / CHANGES, -1.0, 1.0)
    return far, width, np.abs(count), side


def strips(flat, islands, edges, wide, layers, to_lines=None) -> tuple:
    """How deep each point of *flat* lies in a strip of more layers of cloth, and how
    many that strip has. A strip is *wide* along its *edges* (vertex pairs): turned
    edges, or seams with an allowance. The depth is below zero outside, down to
    -``FAR``, and the layers are still those of the nearest strip there: between two
    points both change evenly, so the border is a line, whatever the cells are.
    *to_lines* as for :func:`turned`."""
    to_lines = to_lines or _to_lines
    depth, count = np.full(len(flat), -FAR), np.ones(len(flat))
    kinds = np.round(np.stack([wide, np.abs(layers)], axis=1), 6)
    for kind in np.unique(kinds, axis=0):
        here = kind[0] - to_lines(np.asarray(flat, dtype=np.float64), islands, edges[(kinds == kind).all(axis=1)])
        deeper = here > depth
        depth[deeper], count[deeper] = here[deeper], kind[1]
    return depth, count


def with_seams(edges, seams, step) -> tuple:
    """The points of *edges* and of *seams*, both of ``turned``, as one: each
    takes the strip it lies deeper in. A seam is no edge, so its distances start
    at *step*, and a point on a turned edge stays that edge's."""
    width, far = seams[1], np.maximum(seams[0], step)
    mine = (far - width < edges[0] - edges[1]) & (edges[0] > 1e-5)
    return tuple(np.where(mine, b, a) for a, b in zip(edges, (far, *seams[1:])))


def one_each(points, values) -> tuple:
    """*values* of ``turned`` with one answer for each seam point: *points* gives
    its number, 0 for none. Its vertices become one, so a turned edge that ends at
    a seam keeps its last bit: they all take the values of the nearest strip."""
    order = np.lexsort((-np.abs(values[2]), values[0], points))
    _numbers, first, back = np.unique(points[order], return_index=True, return_inverse=True)
    source = np.empty(len(points), dtype=np.int64)
    source[order] = order[first][back.ravel()]
    source = np.where(points > 0, source, np.arange(len(points)))
    return tuple(column[source] for column in values)


def nearness(flats, islands, borders, runs, points, folded) -> dict:
    """How far each vertex is from the seams and the open edges, along the cloth
    as it is cut. ``{piece: (first, first_number, second, second_number, edge)}``:
    the two nearest seams, numbered from 1 in the order of *runs* (0 for none),
    and the nearest edge that no seam joins. *points* are the seam points by
    piece: their vertices, which become one, get the same values.
    *folded*: folds pressed over, by piece, which are edges too."""
    out, at_point = {}, {}
    for name, flat in flats.items():
        flat, sides = np.asarray(flat, dtype=np.float64), {}
        for number, both in enumerate(runs, 1):
            for piece, run in both:
                if piece == name:
                    sides.setdefault(number, []).extend(zip(run[:-1], run[1:]))
        sewn = {(int(min(e)), int(max(e))) for edges in sides.values() for e in edges}
        far = [_to_lines(flat, islands[name], edges) for edges in sides.values()] + [np.full(len(flat), FAR)] * 2
        far, numbers = np.array(far), np.array([*sides, 0, 0], dtype=np.int32)
        order = np.argsort(far, axis=0, kind="stable")[:2]
        near = np.take_along_axis(far, order, axis=0)
        edge = _to_lines(flat, islands[name], sorted((borders[name] - sewn) | set(folded[name])))
        out[name] = (near[0], numbers[order[0]], near[1], numbers[order[1]], edge)
        for i in np.flatnonzero(points[name]).tolist():
            at_point.setdefault(int(points[name][i]), []).append((name, i))
    for members in at_point.values():
        seams, edge = {0: FAR}, FAR
        for name, i in members:
            d1, n1, d2, n2, e = (column[i] for column in out[name])
            for d, n in ((d1, n1), (d2, n2)):
                seams[int(n)] = min(seams.get(int(n), FAR), float(d))
            edge = min(edge, float(e))
        (n1, d1), (n2, d2) = (sorted(seams.items(), key=lambda s: s[1]) + [(0, FAR)])[:2]
        for name, i in members:
            for column, value in zip(out[name], (d1, n1, d2, n2, edge)):
                column[i] = value
    return out


def evened(flat, tri, value) -> np.ndarray:
    """*value* of each vertex of a piece, evened out over the cloth. Where a
    painted group ends, its half is then an even line instead of the steps of
    the triangles *tri*. Spreading alone draws in a narrow strip, such as a hem
    of two rows; what spreading again takes away tells how much to give back."""
    once = _spread(flat, tri, value)
    twice = _spread(flat, tri, once)
    return 3.0 * (once - twice) + _spread(flat, tri, twice)


def _spread(flat, tri, value, edges=2.2, steps=4) -> np.ndarray:
    """*value* spread over the cloth as heat spreads, over *edges* mean edges."""
    p, value = np.asarray(flat, dtype=np.float64), np.asarray(value, dtype=np.float64)
    if not len(tri) or np.ptp(value) == 0.0:
        return value
    i, j, w, mass, length = [], [], [], np.zeros(len(p)), 0.0
    for k in range(3):
        a, b, c = (tri[:, (k + n) % 3] for n in range(3))
        u, v = p[a] - p[c], p[b] - p[c]
        double = np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-18)
        np.add.at(mass, a, double / 6.0)
        i, j, w = i + [a], j + [b], w + [(u * v).sum(axis=1) / double / 2.0]
        length += np.linalg.norm(p[a] - p[b], axis=1).mean() / 3.0
    i, j, w = map(np.concatenate, (i, j, w))
    mass = np.maximum(mass, 1e-18)
    # No negative weight, so that nothing goes beyond the values there are.
    w = np.maximum(w, 0.0) * (edges * length) ** 2 / (2.0 * steps)

    def spread(x):
        flow = w * (x[i] - x[j])
        return mass * x + np.bincount(i, flow, len(x)) - np.bincount(j, flow, len(x))

    diagonal = mass + np.bincount(i, w, len(p)) + np.bincount(j, w, len(p))
    for _ in range(steps):                  # each solved by conjugate gradients
        rest = mass * value - spread(value)
        way = near = rest / diagonal
        size = least = rest @ near
        for _round in range(200):
            if size <= 1e-12 * least or size <= 0.0:
                break
            out = spread(way)
            step = size / (way @ out)
            value, rest = value + step * way, rest - step * out
            near = rest / diagonal
            size, was = rest @ near, size
            way = near + size / was * way
    return value


def cloth_around(flats, faces, points) -> list:
    """How much of a whole turn of cloth lies round each vertex, as it is cut: half
    at a straight edge, all of it inside. The vertices of one seam point (*points*, 0
    for none, by piece) count together: half where the seam runs out at an open edge,
    all of it where a slit begins. *faces*: ``(corners, starts)`` of each piece, the
    vertices round its faces one after the other and where each face starts."""
    rows = []
    for flat, (corners, starts) in zip(flats, faces):
        flat, last = np.asarray(flat, dtype=np.float64), np.append(starts[1:], len(corners))
        here = np.arange(len(corners))
        before, after = here - 1, here + 1
        before[starts], after[last - 1] = last - 1, starts
        a, b = (flat[corners[k]] - flat[corners] for k in (before, after))
        turn = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))) / (2.0 * np.pi)
        rows.append(np.bincount(corners, turn, minlength=len(flat)))
    number, around = np.concatenate(points), np.concatenate(rows)
    around = np.where(number > 0, np.bincount(number, around)[number], around)
    return np.split(around, np.cumsum([len(row) for row in rows])[:-1])


def cut_corners(flat, boundary) -> np.ndarray:
    """1.0 at each corner of the cut (a turn of 60 degrees or more), else 0.0:
    a lapel's point is not smoothed round."""
    flat = np.asarray(flat, dtype=np.float64)
    beside = {}
    for a, b in boundary:
        beside.setdefault(a, []).append(b)
        beside.setdefault(b, []).append(a)
    out = np.zeros(len(flat), dtype=np.float32)
    for k, ends in beside.items():
        if len(ends) != 2:
            continue
        d1, d2 = flat[k] - flat[ends[0]], flat[ends[1]] - flat[k]
        out[k] = d1 @ d2 < 0.5 * np.linalg.norm(d1) * np.linalg.norm(d2)
    return out
