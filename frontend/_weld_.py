# File: _weld_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0

"""Weld stitched shell seams: the two vertices of each stitch become one.

A soft stitch pulls two vertices together with a spring, and the two sheets
stay separate meshes, so nothing resists folding along the seam. A weld gives
both vertices the same simulated vertex. The triangles on the two sides then
share edges, so the solver finds the same bending hinges, stretch and contact
neighbors there as inside one mesh.

:func:`plan_weld` works on the vertex maps :meth:`Scene.build` assembles from,
after they are numbered and before anything reads them. Every seam a weld
cannot join as one mesh is refused by name: nothing falls back to a spring.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ._weld_rule_ import shortest_edge, stitches_apart

# A chain of unwelded boundary vertices beside a seam edge is a finer side of
# the same seam when it is at most this many times as long as the edge.
_CHAIN_SLACK = 1.2


@dataclass
class WeldSet:
    """The stitches of one seam: ``source[k]`` joins ``target[k]``, each a
    vertex of its own object. ``cross`` is False for a seam within one object,
    where one vertex may be stitched to several."""

    source_name: str
    target_name: str
    source: np.ndarray
    target: np.ndarray
    cross: bool


@dataclass
class Weld:
    """What :func:`plan_weld` decided, in the renumbered vertices."""

    map_by_name: dict
    concat_count: int
    rod_vert_range: tuple
    shell_vert_range: tuple
    # The simulated vertices a weld made.
    seam: np.ndarray
    # Per welded object: its vertices with the seam closed, and the placement
    # they are relative to, which the objects of one welded piece share.
    vertex: dict = field(default_factory=dict)
    position: dict = field(default_factory=dict)
    # Per welded object, the first object of the piece it belongs to, and its
    # triangles in its own vertices.
    piece: dict = field(default_factory=dict)
    faces: dict = field(default_factory=dict)


def seam_vertices(ind, w) -> tuple:
    """The vertex each side of each stitch row stands on: the one with the
    most weight. The row layouts are those of ``Object.stitch``."""
    ind = np.asarray(ind, dtype=np.int64)
    w = np.asarray(w, dtype=np.float64)
    if ind.shape[1] == 6:
        return _dominant(ind[:, :3], w[:, :3]), _dominant(ind[:, 3:], w[:, 3:])
    # [source, target...], whose weights carry the source's own in front only
    # when there is one per index.
    target_w = w[:, 1:] if w.shape[1] == ind.shape[1] else w
    return ind[:, 0], _dominant(ind[:, 1:], target_w)


def _dominant(ind: np.ndarray, w: np.ndarray) -> np.ndarray:
    # A vertex named by several slots stands with the sum of their weights.
    total = (w[:, None, :] * (ind[:, :, None] == ind[:, None, :])).sum(axis=2)
    return ind[np.arange(len(ind)), np.argmax(total, axis=1)]


def _find(parent: dict, v):
    root = v
    while parent.setdefault(root, root) != root:
        root = parent[root]
    while parent[v] != root:
        parent[v], v = root, parent[v]
    return root


def _union(parent: dict, a, b) -> None:
    # The smaller stays the root, so a class is named by its first member.
    first, second = sorted((_find(parent, a), _find(parent, b)))
    parent[second] = first


def _what(s: WeldSet, label: Callable[[str], str]) -> str:
    if s.cross:
        return f"the seam between '{label(s.source_name)}' and '{label(s.target_name)}'"
    return f"the seam in '{label(s.source_name)}'"


def _check_set(s: WeldSet, objects: dict, label) -> None:
    what = f"cannot weld {_what(s, label)}"
    for name in (s.source_name, s.target_name):
        if objects[name].obj_type != "tri":
            raise ValueError(
                f"{what}: '{label(name)}' is not a shell, and a weld joins shells only"
            )
    ends = []
    for name, local in ((s.source_name, s.source), (s.target_name, s.target)):
        vert = np.asarray(objects[name].vertex(True), dtype=np.float64)
        face = np.asarray(objects[name].get("F"), dtype=np.int64)
        ends.append((vert[local], shortest_edge(vert, face)[local]))
    (p, p_edge), (q, q_edge) = ends
    if not (np.isfinite(p_edge) & np.isfinite(q_edge)).all():
        raise ValueError(f"{what}: a stitched vertex belongs to no triangle")
    over, apart, edge = stitches_apart(p, p_edge, q, q_edge)
    if len(over):
        k = int(over[np.argmax(apart[over] / edge[over])])
        raise ValueError(
            f"{what}: {len(over)} of its {len(apart)} stitches join vertices that do "
            f"not start together, such as vertex {int(s.source[k])} and vertex "
            f"{int(s.target[k])}, {apart[k]:.4g} apart beside a triangle edge of "
            f"{edge[k]:.4g}. Give both sides matching vertices and close the seam "
            "(for a merge pair, turn on Weld and click Re-snap), or turn Weld off"
        )
    if s.cross:
        for name, own, other in (
            (s.source_name, s.source, s.target), (s.target_name, s.target, s.source)
        ):
            pairs = np.unique(np.stack([own, other], axis=1), axis=0)
            kept, count = np.unique(pairs[:, 0], return_counts=True)
            if (count > 1).any():
                raise ValueError(
                    f"{what}: vertex {int(kept[np.argmax(count)])} of '{label(name)}' is "
                    "stitched to several vertices of the other side. Give both sides "
                    "matching vertices, turn on Weld and click Re-snap"
                )


def _check_mesh(face: np.ndarray, vert: np.ndarray, seam: np.ndarray, where) -> None:
    """Refuse welded triangles that do not form one sheet along the seam.

    ``face`` and ``vert`` are the welded shells in simulated vertices, ``seam``
    marks the welded ones, and ``where(v)`` names the seam vertex ``v`` is in.
    """
    flat = (face[:, 0] == face[:, 1]) | (face[:, 1] == face[:, 2]) | (face[:, 2] == face[:, 0])
    if flat.any():
        v = next(int(v) for v in face[np.argmax(flat)] if seam[v])
        raise ValueError(
            f"cannot weld {where(v)}: a stitch joins two corners of one triangle"
        )
    key = np.sort(face, axis=1)
    order = np.lexsort(key.T[::-1])
    same = (key[order[1:]] == key[order[:-1]]).all(axis=1)
    if same.any():
        v = int(key[order[int(np.argmax(same))], 0])
        raise ValueError(
            f"cannot weld {where(v)}: two triangles would share all three vertices, "
            "so the two sheets lie on each other rather than meet at an edge"
        )
    edge = np.sort(np.concatenate([face[:, [0, 1]], face[:, [1, 2]], face[:, [2, 0]]]), axis=1)
    edge, count = np.unique(edge, axis=0, return_counts=True)
    on_seam = seam[edge].all(axis=1)
    crowded = np.flatnonzero(on_seam & (count > 2))
    if len(crowded):
        raise ValueError(
            f"cannot weld {where(int(edge[crowded[0], 0]))}: more than two triangles "
            "would meet at one edge, where no single bend is defined. Weld seams that "
            "join border to border, and leave the others as soft stitches"
        )
    # A border edge with both ends welded has its partner missing. A chain of
    # unwelded border vertices running beside it is the other side of the seam,
    # subdivided more finely: a crack, not a hole.
    border = edge[count == 1]
    beside: dict = {}
    for a, b in border.tolist():
        beside.setdefault(a, []).append(b)
        beside.setdefault(b, []).append(a)
    for a, b in edge[on_seam & (count == 1)].tolist():
        limit = _CHAIN_SLACK * float(np.linalg.norm(vert[a] - vert[b]))
        for first in beside[a]:
            last, at, length = a, first, float(np.linalg.norm(vert[a] - vert[first]))
            while not seam[at] and length <= limit:
                onward = [n for n in beside[at] if n != last]
                if len(onward) != 1:
                    break
                last, at = at, onward[0]
                length += float(np.linalg.norm(vert[last] - vert[at]))
            if at == b and last != a and length <= limit:
                raise ValueError(
                    f"cannot weld {where(a)}: one side has vertices between two welded "
                    "ones that the other side does not. Give both sides matching "
                    "vertices along the seam"
                )


def plan_weld(
    objects: dict,
    sets: list,
    map_by_name: dict,
    concat_count: int,
    rod_vert_range: tuple,
    shell_vert_range: tuple,
    label: Callable[[str], str],
) -> Optional[Weld]:
    """Join the vertices ``sets`` names. None when there is nothing to weld.

    ``objects`` holds the simulated objects by name, ``map_by_name`` each one's
    local-to-simulated vertex map, and ``label(name)`` an object's shown name.
    The kept numbers close up in order, so the rod, shell and interior ranges
    stay contiguous. Raises ``ValueError`` for a seam that cannot be welded.
    """
    sets = [s for s in sets if len(s.source)]
    if not sets:
        return None
    maps = {name: np.asarray(m, dtype=np.int64) for name, m in map_by_name.items()}
    parent: dict = {}
    pieces: dict = {}
    owner: dict = {}
    for s in sets:
        _check_set(s, objects, label)
        _union(pieces, s.source_name, s.target_name)
        source, target = maps[s.source_name][s.source], maps[s.target_name][s.target]
        for a, b in zip(source.tolist(), target.tolist()):
            _union(parent, a, b)
            owner.setdefault(a, s)
            owner.setdefault(b, s)

    order = {name: i for i, name in enumerate(objects)}
    members: dict = {}
    for name in pieces:
        members.setdefault(_find(pieces, name), []).append(name)
    piece = {}
    for names in members.values():
        names.sort(key=order.__getitem__)
        for name in names:
            piece[name] = names[0]

    kept = np.arange(concat_count, dtype=np.int64)
    for v in parent:
        kept[v] = _find(parent, v)
    alive = kept == np.arange(concat_count)
    number = np.cumsum(alive) - 1
    new = number[kept]
    count = int(alive.sum())
    seam = np.zeros(count, dtype=bool)
    seam[new[list(parent)]] = True
    named = {int(new[v]): s for v, s in owner.items()}

    # Every member of a class stands once in the middle of it.
    total = np.zeros((count, 3))
    share = np.zeros(count)
    for name in piece:
        old, first = np.unique(maps[name], return_index=True)
        world = np.asarray(objects[name].vertex(True), dtype=np.float64)[first]
        np.add.at(total, new[old], world)
        np.add.at(share, new[old], 1.0)
    world = total / np.maximum(share, 1.0)[:, None]

    welded = {name: new[m] for name, m in maps.items()}
    faces = {name: np.asarray(objects[name].get("F"), dtype=np.int64) for name in piece}
    face = np.concatenate([welded[name][f] for name, f in faces.items()])
    _check_mesh(face, world, seam, lambda v: _what(named[v], label) if v in named else "the seam")

    position = {}
    for name in piece:
        lead = objects[piece[name]].position
        if not np.allclose(objects[name].position, lead, rtol=0.0, atol=1e-12) and any(
            p.operations for p in objects[name].pin_list
        ):
            raise ValueError(
                f"cannot weld '{label(name)}' to '{label(piece[name])}': its pins are "
                "moved, and the two are placed by different at() positions. Place both "
                "with the same at()"
            )
        position[name] = [float(x) for x in lead]

    def bound(end: int) -> int:
        return int(alive[:end].sum())

    return Weld(
        map_by_name=welded,
        concat_count=count,
        rod_vert_range=tuple(bound(v) for v in rod_vert_range),
        shell_vert_range=tuple(bound(v) for v in shell_vert_range),
        seam=np.flatnonzero(seam),
        vertex={name: world[welded[name]] - np.asarray(position[name]) for name in piece},
        position=position,
        piece=piece,
        faces=faces,
    )


def fold_edges(weld: Weld, s: WeldSet, angle: np.ndarray, label) -> tuple:
    """The edges a seam closed, in simulated vertices, and the angle each rests
    at: the mean of its two stitches', ``angle`` holding one per stitch. At a
    dart's tip, which no stitch names, it is that of the one stitch."""
    run = []
    for name in dict.fromkeys((s.source_name, s.target_name)):
        face = weld.faces[name]
        edge = np.concatenate([face[:, [0, 1]], face[:, [1, 2]], face[:, [2, 0]]])
        _, at, count = np.unique(
            np.sort(edge, axis=1), axis=0, return_index=True, return_counts=True)
        run.append(np.asarray(weld.map_by_name[name], dtype=np.int64)[edge[at[count == 1]]])
    run = np.concatenate(run)
    pair, side, count = np.unique(
        np.sort(run, axis=1), axis=0, return_inverse=True, return_counts=True)

    given: dict = {}
    source = np.asarray(weld.map_by_name[s.source_name], dtype=np.int64)[s.source]
    for v, x in zip(source.tolist(), angle.tolist()):
        given.setdefault(v, []).append(x)
    stitched = set(weld.seam.tolist())
    edges, rest = [], []
    for k in np.flatnonzero(count == 2):
        ends = pair[k].tolist()
        named = [np.mean(given[v]) for v in ends if v in given]
        if not named or any(v in stitched and v not in given for v in ends):
            continue
        first, second = run[side.reshape(-1) == k]
        # Two triangles wound alike run along their shared edge in opposite
        # directions, which is what gives the angle's sign a meaning.
        if (first == second).all():
            raise ValueError(
                f"cannot fold {_what(s, label)}: the normals of its two sides point to "
                "opposite sides of the cloth, so its bend_angle has no direction. Flip one side"
            )
        edges.append(ends)
        rest.append(np.mean(named))
    return np.array(edges, dtype=np.int64).reshape(-1, 2), np.array(rest, dtype=np.float64)


def close_velocity(weld: Weld, velocity: np.ndarray, per_object) -> None:
    """Give each welded vertex the mean of what its members were given.
    ``per_object`` yields ``(simulated vertices, their velocities)``."""
    total = np.zeros((weld.concat_count, 3))
    share = np.zeros(weld.concat_count)
    for index, given in per_object:
        np.add.at(total, index, given)
        np.add.at(share, index, 1.0)
    velocity[weld.seam] = total[weld.seam] / share[weld.seam][:, None]


def check_reference(weld: Weld, given: dict, combined: np.ndarray, label) -> None:
    """Refuse bending references that put a welded seam in two places.

    ``given[name]`` is a welded object's own reference shape and ``combined``
    the one array the solver reads, where a seam vertex has one position.
    """
    for name, own in given.items():
        index = weld.map_by_name[name]
        off = np.linalg.norm(combined[index] - own, axis=1)
        face_edge = shortest_edge(own, weld.faces[name])
        bad = np.flatnonzero(off > 2.0 * WELD_REACH * face_edge)
        if len(bad):
            raise ValueError(
                f"cannot weld '{label(name)}': its bending reference shape does not meet "
                f"its neighbor's along the seam ({off[bad].max():.4g} apart). Place the "
                "reference shapes so the seam is closed in them too, or turn Weld off"
            )
