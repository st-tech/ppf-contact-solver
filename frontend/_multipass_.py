# File: _multipass_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0

"""Carry a scene over to cloth refined where a run of it was not resolved.

:mod:`frontend._refine_` finds the finer mesh; this module gives it everything
the scene holds on the coarse one, so the next pass is the same scene. All the
shells are refined as one mesh, because the two sides of a seam between them
have to be cut at the same places.

However many passes there were, the cloth is refined from the scene the first
one ran. What every run asked for is kept with the scene it led to.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable, Optional

import numpy as np

from . import _refine_

if TYPE_CHECKING:
    from ._scene_ import Scene
    from ._scene_object_ import Object
    from ._session_ import FixedSession, Session, SessionManager

# Times its contact gap and offset, an edge keeps the mesh neighbors of a vertex
# out of its contact: the gap may take half of the height of a triangle less
# twice the offset (`_contact_gap_limit_`), a triangle is 0.87 as high as its
# edge is long, and an edge may be cut to 0.71 of the length aimed for.
_EDGE_PER_GAP = 3.3


def _is_cloth(obj: "Object") -> bool:
    return obj.obj_type == "tri" and not obj.static and not obj.pdrd


def _largest(obj: "Object", key: str) -> float:
    """The largest value *key* takes on *obj*, animated and mapped included."""
    values = [float(obj.param.get(key))]
    values += [float(v) for v in obj.param_anim.get(key, ())]
    if key in obj.param_spatial:
        values.append(float(obj.param_spatial[key][2]))
    return max(values)


@dataclass
class _Passes:
    """How a refined scene came about.

    Attributes:
        scene: The scene of the first pass.
        rest, tri: Its cloth, joined.
        mesh: What that was refined to.
        vertex: Of each object, the vertices it has in *mesh*.
        runs: What the runs so far asked for.
    """

    scene: "Scene"
    rest: np.ndarray
    tri: np.ndarray
    mesh: _refine_.Refined
    vertex: dict[str, np.ndarray]
    runs: list[_refine_.Evidence]


def _refined_pin(pin, obj: "Object", mesh: _refine_.Refined):
    """The pin of the coarse mesh on the refined one: what lies between pinned
    vertices is pinned, and moves as they do."""
    from ._scene_pin_ import (
        MoveByOperation,
        MoveToOperation,
        PinHolder,
        TransformKeyframeOperation,
    )

    index = np.asarray(pin.index, dtype=np.int64)
    if len(np.unique(index)) != len(index):
        raise ValueError(
            f"a pin of '{obj.name}' lists a vertex twice, so what an added "
            "vertex beside it takes is not defined"
        )
    chosen = np.zeros(mesh.source_count, dtype=bool)
    chosen[index] = True
    added = np.flatnonzero(mesh.wholly_among(chosen))
    added = added[added >= mesh.source_count]
    place = np.zeros(mesh.source_count, dtype=np.int64)
    place[index] = np.arange(len(index))
    parent, weight = place[mesh.parent[added]], mesh.weight[added]

    def grown(values):
        values = np.asarray(values, dtype=np.float64)
        return np.concatenate((values, np.einsum("nk,nk...->n...", weight, values[parent])))

    data = pin._data
    operations = []
    for op in data.operations:
        if isinstance(op, MoveByOperation):
            op = replace(op, delta=grown(op.delta))
        elif isinstance(op, MoveToOperation):
            op = replace(op, target=grown(op.target))
        elif isinstance(op, TransformKeyframeOperation):
            op = replace(op, local_vert=grown(op.local_vert))
        operations.append(op)
    holder = PinHolder(obj, np.concatenate((index, added)).tolist())
    holder._data = replace(
        data,
        index=holder._data.index,
        operations=operations,
        pull_weights=None if data.pull_weights is None else grown(data.pull_weights),
    )
    return holder


def _refined_object(obj: "Object", now: "Object", mesh: _refine_.Refined, name: str) -> "Object":
    """*obj* on the refined mesh, uploaded as the asset *name*, with the
    parameters of *now*, the same object in the last pass."""
    count = mesh.source_count
    obj._asset.add.tri(name, mesh.on_vertices(obj.get("V")), mesh.tri.astype(np.int32))
    new = copy.copy(obj)
    new._name = name
    # A setting changed on one pass must not reach another.
    for key in ("_param", "_param_anim"):
        setattr(new, key, copy.deepcopy(getattr(now, key)))
    new._transform_animation = copy.deepcopy(obj._transform_animation)
    for key, value in vars(new).items():
        if isinstance(value, list):
            setattr(new, key, list(value))

    for key in ("_color", "_velocity", "_bend_rest_vert", "_rest_vert"):
        value = getattr(obj, key)
        if value is not None and np.ndim(value) == 2 and len(value) == count:
            setattr(new, key, mesh.on_vertices(value))
    for key in ("_bend_rest_vert_anim", "_rest_vert_anim"):
        value = getattr(obj, key)
        if value is not None:
            setattr(new, key, np.stack([mesh.on_vertices(x) for x in value]))
    new._param_spatial = {
        key: ([np.clip(mesh.on_vertices(w), 0.0, 1.0) for w in frames], list(times), target)
        for key, (frames, times, target) in obj._param_spatial.items()
    }
    new._param_spatial_elem = {}
    new._param_scale = {key: mesh.on_vertices(f) for key, f in obj._param_scale.items()}
    if obj._uv is not None and len(obj._uv):
        new._uv = list(mesh.on_corners(np.stack([np.asarray(u).reshape(3, 2) for u in obj._uv])))
    if obj._fold_edge is not None:
        new._fold_edge, row = mesh.split_edges(obj._fold_edge)
        new._fold_angle = obj._fold_angle[row]
    if obj._angle_edge is not None:
        new._angle_edge, row = mesh.split_edges(obj._angle_edge)
        new._angle_value = obj._angle_value[:, row]
    if obj._line_edge is not None:
        new._line_edge, row = mesh.split_edges(obj._line_edge)
        new._line_id, new._line_value = obj._line_id[row], obj._line_value[row]
    new._pin = [_refined_pin(pin, new, mesh) for pin in obj._pin]
    return new


def _grown_rows(values, rows, weight):
    """Values given per stitch row, with those of the added rows; one value, a
    word or None stays as it is."""
    if values is None or isinstance(values, str) or np.ndim(values) == 0:
        return values
    values = np.asarray(values, dtype=np.float64)
    return np.concatenate((values, (values[rows] * weight).sum(axis=1)))


def _grown_stitches(ind, w, new):
    """The rows of a stitch set, with one from vertex to vertex for each of the
    local pairs *new*."""
    ind, w = np.asarray(ind), np.asarray(w)
    side = ind.shape[1] - 3
    more = np.concatenate((np.repeat(new[:, :1], side, axis=1), np.repeat(new[:, 1:], 3, axis=1)), axis=1)
    share = np.zeros(more.shape)
    share[:, 0] = share[:, side] = 1.0
    return (
        np.concatenate((ind, more.astype(ind.dtype))),
        np.concatenate((w, share.astype(w.dtype))),
    )


def _source_of(scene: "Scene", cloth) -> "Scene":
    """The scene the first pass ran, checked to be the one *scene* came from."""
    passes = getattr(scene, "_passes", None)
    if passes is None:
        return scene
    for name, obj in cloth:
        if name not in passes.vertex or len(obj.get("V")) != len(passes.vertex[name]):
            raise ValueError(
                f"'{name}' was added after the scene was refined; add it to the "
                "scene of the first pass"
            )
    for cs in scene._cross_stitch[len(passes.scene._cross_stitch):]:
        for side in (cs["source_name"], cs["target_name"]):
            if side in passes.vertex:
                raise ValueError(
                    f"'{side}' was stitched after the scene was refined; stitch it "
                    "in the scene of the first pass"
                )
    return passes.scene


def refine_scene(
    scene: "Scene",
    session: "FixedSession",
    max_increase: float = _refine_.INCREASE,
    objects: Optional[list[str]] = None,
) -> "Scene":
    """See :meth:`Scene.refine`."""
    if not (np.isfinite(max_increase) and max_increase >= 1.0):
        raise ValueError(f"the increase must be at least 1, got {max_increase}")
    fixed = session.fixed_scene
    if fixed is None:
        raise ValueError("the session holds no scene to refine by")
    ran = [(name, obj) for name, obj in scene._object.items() if _is_cloth(obj)]
    if not ran:
        raise ValueError("the scene has no cloth to refine: no shell in it is simulated")
    before = getattr(scene, "_passes", None)
    if objects is None and before is not None:
        # As in the pass before: what that one left alone stays so.
        ran = [(n, o) for n, o in ran if n in before.vertex or n not in before.scene._object]
    if objects is not None:
        if not objects:
            raise ValueError("no object to refine is named")
        if unknown := sorted(set(objects) - {name for name, _ in ran}):
            raise ValueError(f"no simulated shell of the scene is named {', '.join(map(repr, unknown))}")
        ran = [(name, obj) for name, obj in ran if name in objects]
        if before is not None and set(before.vertex) != set(objects):
            raise ValueError(
                f"the scene was refined at {', '.join(map(repr, before.vertex))}; "
                "name the same objects for every pass"
            )
    source = _source_of(scene, ran)
    passes = before

    # ---- the cloth of the first pass, joined
    cloth = [(name, source._object[name]) for name, _ in ran]
    tri, min_edge, rest, starts, offset = [], [], [], [], []
    vertex_range, face_range = {}, {}
    n = m = 0
    for (name, obj), (_, now) in zip(cloth, ran, strict=True):
        start = np.asarray(obj.vertex(True), dtype=np.float64)
        f = np.asarray(obj.get("F"), dtype=np.int64)
        vertex_range[name], face_range[name] = (n, n + len(start)), (m, m + len(f))
        rest.append(start if obj._rest_vert is None else obj._rest_vert)
        tri.append(f + n)
        gap = _largest(now, "contact-gap") + _largest(now, "contact-offset")
        min_edge.append(np.full(len(start), _EDGE_PER_GAP * gap))
        starts.append(start)
        offset.append(np.full(len(start), _largest(now, "contact-offset")))
        n, m = n + len(start), m + len(f)
    tri, rest = np.concatenate(tri), np.concatenate(rest)
    edges, _ = _refine_.edge_table(tri)

    # ---- what the run on *scene* was not right about
    mesh = None if passes is None else passes.mesh
    x, t = (rest, tri) if mesh is None else (mesh.on_vertices(rest), mesh.tri)
    order = np.empty(len(x), dtype=np.int64)
    for name, obj in ran:
        at = np.asarray(fixed._map_by_name.get(name, ()), dtype=np.int64)
        where = np.arange(*vertex_range[name]) if passes is None else passes.vertex[name]
        if len(at) != len(where):
            raise ValueError(
                f"'{name}' has {len(where)} vertices and the session simulated "
                f"{len(at)}; refine by a session of this very scene"
            )
        order[where] = at
    last = session.get.latest_frame()
    if last < 1:
        raise ValueError("the session has no frame yet; run it before refining by it")

    def shapes():
        # The first frame is the pose the pieces were placed in, which says
        # nothing of how the cloth folds.
        for k in range(1, last + 1):
            got = session.get.vertex(k)
            if got is not None:
                yield got[0][order]

    face = np.arange(m) if mesh is None else mesh.face_source
    stiffness = {key: np.empty(m) for key in ("young-mod", "bend", "density")}
    side = np.empty(m)
    for name, obj in ran:
        a, b = face_range[name]
        for key, value in stiffness.items():
            value[a:b] = float(obj.param.get(key))
        corner = rest[tri[a:b]]
        area = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        side[a:b] = np.sqrt(0.5 * np.linalg.norm(area, axis=1).sum())
    energy = _refine_.measure(
        x, t, shapes(), *(stiffness[key][face] for key in ("young-mod", "bend", "density")), side[face]
    )
    runs = [] if passes is None else list(passes.runs)
    runs.append(_refine_.evidence(x, t, energy, mesh))

    # ---- what holds edges together, or whole
    seams: list[tuple] = []
    for name, obj in cloth:
        if obj._stitch is not None:
            ind, w = obj._stitch
            seams.append((name, None, _refine_.Seam(np.asarray(ind) + vertex_range[name][0], w, edges)))
    for cs in source._cross_stitch:
        target = cs["target_name"]
        sides = [
            vertex_range[s][0] if s in vertex_range else None for s in (cs["source_name"], target)
        ]
        ind = np.asarray(cs["ind"], dtype=np.int64)
        if None not in sides:
            seams.append(
                (cs["source_name"], cs, _refine_.Seam(ind + np.repeat(sides, 3), cs["w"], edges))
            )
            continue
        # Stitched to what is not refined: the edges between stay whole.
        for k, first in enumerate(sides):
            if first is not None:
                half = slice(3 * k, 3 * k + 3)
                held = np.zeros(n, dtype=bool)
                held[ind[:, half][np.asarray(cs["w"])[:, half] != 0.0] + first] = True
                seams.append((None, cs, edges[held[edges].all(axis=1)]))
    whole = [s if isinstance(s, np.ndarray) else s.fixed for _, _, s in seams]
    for tie in source._tie:
        held = np.zeros(n, dtype=bool)
        if tie["source_name"] in vertex_range:
            held[tie["vertex"] + vertex_range[tie["source_name"]][0]] = True
        whole.append(edges[held[edges].all(axis=1)])

    links = [s.link for _, _, s in seams if isinstance(s, _refine_.Seam)]
    mesh = _refine_.refine(
        rest,
        tri,
        runs,
        int(round(max_increase * m)),
        link=np.concatenate(links) if links else None,
        fixed=np.concatenate(whole) if whole else None,
        min_edge=np.concatenate(min_edge),
        start=np.concatenate(starts),
        offset=np.concatenate(offset),
    )

    new = copy.copy(scene)
    new._object = dict(scene._object)
    new._cross_stitch = list(source._cross_stitch) + scene._cross_stitch[len(source._cross_stitch):]
    number, vertex = {}, {}
    taken = set(scene.asset_manager.list())
    for name, obj in cloth:
        part, number[name] = mesh.part(vertex_range[name], face_range[name])
        base, k = re.sub(r"\+\d+$", "", obj.name), 2
        while f"{base}+{k}" in taken:
            k += 1
        taken.add(f"{base}+{k}")
        vertex[name] = np.flatnonzero(number[name] >= 0)
        new._object[name] = _refined_object(obj, scene._object[name], part, f"{base}+{k}")
    new._passes = _Passes(source, rest, tri, mesh, vertex, runs)
    new.add = type(scene.add)(new)
    new.info = type(scene.info)(new._name, new)

    for name, cs, seam in seams:
        if not isinstance(seam, _refine_.Seam):
            continue
        pairs, rows, weight = seam.added(mesh)
        if len(pairs) == 0:
            continue
        if cs is None:
            local = number[name][pairs]
            obj = new._object[name]
            obj._stitch = _grown_stitches(*obj._stitch, local)
            obj._stitch_rest_length = _grown_rows(obj._stitch_rest_length, rows, weight)
            continue
        local = np.stack(
            (number[cs["source_name"]][pairs[:, 0]], number[cs["target_name"]][pairs[:, 1]]), axis=1
        )
        ind, w = _grown_stitches(cs["ind"], cs["w"], local)
        grown = dict(cs, ind=ind, w=w)
        for key in ("rest_length", "bend_angle"):
            grown[key] = _grown_rows(cs[key], rows, weight)
        at = next(i for i, item in enumerate(new._cross_stitch) if item is cs)
        new._cross_stitch[at] = grown
    return new


def pass_increase(last: float, k: int, count: int) -> float:
    """How many times the first triangles refinement *k* of *count* may have,
    in equal factors up to *last*. Spent at once, they would all go where the
    coarsest mesh asks for them, before a finer one has shown better."""
    return last ** (k / count)


def run_passes(
    manager: "SessionManager",
    scene: "Scene",
    passes: int,
    setup: Optional[Callable[["Session"], object]],
    name: str,
    max_increase: float,
    objects: Optional[list[str]] = None,
) -> list["FixedSession"]:
    """See :meth:`SessionManager.multipass`."""
    if passes < 1:
        raise ValueError(f"at least one pass is needed, got {passes}")
    if not (np.isfinite(max_increase) and max_increase >= 1.0):
        raise ValueError(f"the increase must be at least 1, got {max_increase}")
    done: list = []
    for k in range(passes):
        if done:
            scene = refine_scene(scene, done[-1], pass_increase(max_increase, k, passes - 1), objects)
        session = manager.create(scene.build(), f"{name}-{k + 1}")
        if setup is not None:
            setup(session)
        session = session.build()
        session.start(blocking=True)
        if not session.finished():
            raise RuntimeError(f"pass {k + 1} of {passes} did not finish; see {session.output.path}")
        done.append(session)
    return done
