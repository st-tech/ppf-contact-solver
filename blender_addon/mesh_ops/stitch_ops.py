# File: mesh_ops/stitch_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Topstitch: a row of stitches one can see, beside a seam or an edge. It is
# drawn on the flat pattern and laid on the cloth as a trimming that bends
# (``fasten_ops``), so it is as straight as the cloth it is on.

import hashlib
import json
import zlib

import bpy  # pyright: ignore
import numpy as np
from bpy.props import BoolProperty, FloatProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore
from mathutils import Vector  # pyright: ignore
from mathutils.bvhtree import BVHTree  # pyright: ignore

from ..core import buttonhole as buttonholes
from ..core import finished, selection, stitches
from ..core import seam as seam_math
from ..core.availability import refuse_when_unavailable
from ..core.linked_data import linked_data_refusal
from ..core.numpy_mesh_utils import loop_triangle_indices
from ..core.op_reports import told as speaker
from ..core.stepped_op import SteppedOperator
from ..i18n.text import iface_
from . import dent_ops, fasten_ops, finished_ops, seam_ops, stitch_line_ops

MARK = "ppf_topstitch"
# On the thread of a stitch line: which line, how it is sewn, and where it was drawn.
LINE = "ppf_topstitch_line"
HOLE = "ppf_buttonhole"         # on a worked buttonhole; on a material: the dark in its slit
ALL = "*"
# On a row, bar tack or buttonhole: what was asked for, as the tool takes it, so
# it can be asked for again.
TOLD = "ppf_stitching"
# A machine goes down close to where it came up. As the ends dive in, about a seventh
# of the row shows as gap.
OFFSET, LENGTH, GAP, THREAD = 0.002, 0.003, 0.0002, 0.0004
BAR = 0.002      # the width of a bar tack
LIP = 0.0016     # the width of the threads on one side of a buttonhole


def runs_of_seam(scene, piece, name) -> list:
    """The runs of the seam *name* on *piece*: two when it is sewn to itself."""
    found = []
    for pair, seams, source, target in finished_ops._sewn_pairs(scene):
        problem = seam_ops.seam_problem(scene, pair) if piece in (source, target) else None
        for seam in seams:
            if seam["name"] == name and piece in (source, target):
                if problem:
                    raise ValueError(problem)
                found += [list(seam[side]) for side, obj in (("a", source), ("b", target)) if obj is piece]
    if not found:
        raise ValueError(iface_("'{piece}' has no seam named '{name}'").format(piece=piece.name, name=name))
    return found


def _toward_cloth(run, flat, tri, borders) -> float:
    """1 when the cloth lies to the left of *run* along a cut edge, -1 to the
    right. 1 off the cut edges: the row is to the left there."""
    if not finished.on_cut_edge(run, borders):
        return 1.0
    # Only the triangles along the run are looked up.
    third = {}
    for a, b, c in tri[np.isin(tri, run).sum(axis=1) >= 2].tolist():
        for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
            third[(min(p, q), max(p, q))] = r
    side = 0.0
    for a, b in zip(run, run[1:]):
        (ux, uy), (vx, vy) = flat[b] - flat[a], flat[third[(min(a, b), max(a, b))]] - flat[a]
        side += ux * vy - uy * vx
    return 1.0 if side >= 0.0 else -1.0


def _pattern(scene, piece) -> tuple:
    """``(pattern lengths per meter, corners of the triangles and each vertex
    on the pattern in meters, triangles)``. The arrays are not to be written to."""
    return fasten_ops.read_once(piece, "in meters", lambda: _pattern_now(scene, piece))


def _pattern_now(scene, piece) -> tuple:
    read = fasten_ops._triangles(scene, piece)
    corners, per_unit = read[0], fasten_ops.pattern_per_meter(scene, piece, read)
    tri = loop_triangle_indices(piece.data)
    flat = np.zeros((len(piece.data.vertices), 2))
    flat[tri] = corners / per_unit
    return per_unit, corners / per_unit, flat, tri


def ready_steps(scene, piece):
    """``fasten_ops.ready_steps`` for stitches, which are drawn on the pattern in meters."""
    return fasten_ops.ready_steps(scene, piece, lambda: _pattern(scene, piece))


def _different(points) -> bool:
    return len(points) >= 2 and bool((np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9).all())


def beside_runs(scene, piece, runs, offset, length, gap) -> list:
    """The stitches beside *runs* of vertices, as ``(line, stitches)`` on the
    pattern in meters. They follow the edge as the finished view draws it."""
    _per_unit, _corners, flat, tri = _pattern(scene, piece)
    borders = finished.boundary(*finished_ops._mesh_arrays(piece))[0]
    rows = []
    for run in runs:
        run = [int(v) for v in run]
        if len(run) < 2 or min(run) < 0 or max(run) >= len(flat):
            raise ValueError(iface_("A run is two or more vertices of '{name}' in order").format(name=piece.name))
        closed = run[0] == run[-1]
        path = flat[run[:-1] if closed else run]
        if not _different(path):
            raise ValueError(iface_("A run is two or more vertices of '{name}' in order").format(name=piece.name))
        rows += [(line, stitches.row(line, length, gap))
                for line in stitches.beside(stitches.rounded(path, closed), offset * _toward_cloth(run, flat, tri, borders), closed)]
    return rows


def _points(scene, piece, points) -> np.ndarray:
    """*points* ``(u, v)`` of the pattern of *piece*, in meters."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError(iface_("A point of the pattern is two numbers, u and v"))
    points = points / _pattern(scene, piece)[0]
    if not _different(points):
        raise ValueError(iface_("A path is two or more different points"))
    return points


def along_path(scene, piece, path, offset, length, gap) -> list:
    """The stitches *offset* to the left of *path*, points ``(u, v)`` of the
    pattern. One that ends where it starts is closed."""
    path = _points(scene, piece, path)
    closed = len(path) > 3 and bool(np.linalg.norm(path[0] - path[-1]) <= 1e-9)
    return [(line, stitches.row(line, length, gap))
            for line in stitches.beside(path[:-1] if closed else path, offset, closed)]


def _line_ids(piece, line) -> dict:
    """The stitch line *line* of *piece*, or all of them for ``ALL``, as ``{id: name}``."""
    rows = {item.line_id: item.name for item in piece.ppf_stitch_lines}
    if line == ALL and ALL not in rows.values():
        if not rows:
            raise ValueError(iface_("'{piece}' has no stitch line").format(piece=piece.name))
        return rows
    return {stitch_line_ops.find_line(piece, line).line_id: line}


def _line_paths(scene, piece, ids) -> list:
    """The stitch lines *ids* of *piece* as ``(path, closed)`` on the pattern in
    meters. One that crosses a cut of the UV map goes on where the other side is."""
    seam_ops._sync_edit(piece)
    _per_unit, corners, _places, tri = _pattern(scene, piece)
    edges, of = stitch_line_ops.edge_ids(piece)
    wanted = {tuple(sorted(e)) for e in edges[np.isin(of, list(ids))].tolist()}
    sides = {}                          # each edge in the triangles beside it
    # Only the triangles along the lines are looked up.
    beside = np.isin(tri, edges[np.isin(of, list(ids))]).sum(axis=1) >= 2
    for (a, b, c), at in zip(tri[beside].tolist(), corners[beside]):
        for p, q, i, j in ((a, b, 0, 1), (b, c, 1, 2), (c, a, 2, 0)):
            if (min(p, q), max(p, q)) in wanted:
                sides.setdefault((p, q), []).append((at[i], at[j]))
                sides.setdefault((q, p), []).append((at[j], at[i]))
    if not wanted or any(edge not in sides for edge in wanted):
        raise ValueError(iface_("The stitch line on '{piece}' has no cloth along it. Draw it again").format(piece=piece.name))
    meets = lambda p, q: float(np.linalg.norm(p - q)) <= 1e-7
    out = []
    for k in ids:
        for chain, closed in seam_math.chains_from_edges([tuple(e) for e in edges[of == k].tolist()]):
            chain = seam_ops.seam_chain(chain, closed)
            steps, paths = list(zip(chain, chain[1:])), []
            for n, step in enumerate(steps):
                on = [s for s in sides[step] if paths and meets(paths[-1][-1], s[0])]
                if not on:
                    after = sides[steps[n + 1]] if n + 1 < len(steps) else []
                    on = [s for s in sides[step] if any(meets(s[1], t[0]) for t in after)] or sides[step]
                    paths.append([on[0][0]])
                paths[-1].append(on[0][1])
            for path in paths:
                path = np.array([path[0], *(q for p, q in zip(path, path[1:]) if not meets(p, q))])
                loop = len(path) > 3 and meets(path[0], path[-1])
                if len(path) > 1:
                    out.append((path[:-1] if loop else path, loop))
    return out


def _digest(paths) -> str:
    return hashlib.sha1(b"".join(np.round(path, 7).tobytes() + bytes([loop]) for path, loop in paths)).hexdigest()


def along_line(scene, piece, line, thread, offset=0.0, length=LENGTH, gap=GAP) -> tuple:
    """``(rows, told)``: the stitches *offset* beside the stitch line *line* of
    *piece*, and what ``LINE`` keeps of it."""
    every = line == ALL
    ids = _line_ids(piece, line)
    every = every and ALL not in ids.values()
    paths = _line_paths(scene, piece, ids)
    rows = [(part, stitches.row(part, length, gap))
            for path, loop in paths for part in stitches.beside(path, offset, loop)]
    return rows, {"id": 0 if every else next(iter(ids)), "name": line, "offset": offset, "length": length, "gap": gap,
                  "thread": thread, "drawn": _digest(paths)}


def threads_of(scene, piece, item=None) -> list:
    """The objects of *scene* that show the thread of the stitch line *item* of
    *piece*, or of any line of it."""
    found = [o for o in scene.objects if LINE in o and fasten_ops.modifier(o) is not None and fasten_ops.setting(o, "Piece") == piece]
    if item is None:
        return found
    told = [(o, json.loads(o[LINE])) for o in found]
    known = {row.line_id for row in piece.ppf_stitch_lines}
    return [o for o, line in told
            if line["id"] == item.line_id or line["id"] not in known and line["id"] and line["name"] == item.name]


@fasten_ops.reads_once()
def follow_lines(scene, pieces) -> list:
    """Draw the threads on *pieces* again whose stitch line has moved since, as
    when it was drawn again. One whose line is gone stays where it is."""
    done = []
    for piece in pieces:
        for obj in threads_of(scene, piece):
            told = json.loads(obj[LINE])
            names = {item.line_id: item.name for item in piece.ppf_stitch_lines}
            # A line drawn again under its name has a new id.
            name = ALL if not told["id"] else names.get(told["id"], told["name"])
            if not names or name != ALL and name not in names.values():
                continue
            if _digest(_line_paths(scene, piece, _line_ids(piece, name))) != told["drawn"]:
                topstitch(scene, piece, line=name, name=obj.name,
                          **{k: told[k] for k in ("offset", "length", "gap", "thread")})
                done.append(obj.name)
    return done


def told(obj) -> dict:
    """What the row, bar tack or buttonhole *obj* was asked for, with its
    material now; empty for one made before this was kept."""
    if TOLD not in obj:
        return {}
    own = obj.data.materials[0] if obj.data.materials else None
    return {**json.loads(obj[TOLD]), "material": own.name if own is not None else ""}


def _keep(scene, done, kind, inside, lift, **asked) -> dict:
    """Write on the object of *done* what was asked for. *inside* and *lift*
    left out stay as they were."""
    obj = scene.objects[done["object"]]
    was = json.loads(obj[TOLD]) if TOLD in obj else {}
    was = {key: was[key] for key in ("inside", "lift") if key in was}
    given = {key: value for key, value in (("inside", inside), ("lift", lift)) if value is not None}
    obj[TOLD] = json.dumps({"kind": kind, **was, **given, **asked})
    return done


def bar(scene, piece, a, b, width, thread) -> list:
    """The stitches of a bar tack from *a* to *b*, points ``(u, v)`` of the pattern."""
    if width < 2.0 * thread:
        raise ValueError(iface_("A bar tack is at least two threads wide"))
    a, b = _points(scene, piece, [a, b])
    line = stitches.zigzag(a, b, width, thread)
    return [(line, stitches.parts(line))]


def _drawn(scene, piece, rows, thread, close=False) -> tuple:
    """``(vertices, faces, left out)`` of *rows* of stitches: x and y at the u
    and v of *piece*, z in meters, and how many had no cloth under them."""
    per_unit, corners = _pattern(scene, piece)[:2]
    parts, off_cloth = [], 0
    for line, ends in rows:
        row = stitches.threads(line, ends, thread, close)
        # A stitch is whole or not there: both ends and its middle are on cloth.
        spots = np.stack([row[:, 2, :2], row[:, -3, :2], row[:, :, :2].mean(axis=1)], axis=1)
        on = (_off_cloth(corners, spots) < 1e-6).all(axis=1)
        parts.append(row[on])
        off_cloth += len(on) - int(on.sum())
    row = np.concatenate(parts)
    if not len(row):
        raise ValueError(iface_("No stitch fits there: none would lie on '{name}'").format(name=piece.name))
    verts = row.reshape(-1, 3)
    verts[:, :2] *= per_unit
    return verts, stitches.faces(len(row)), off_cloth


def tell_by_hand(scene, obj, piece, seed) -> None:
    """Keep with each point of the stitches *obj* how far it moves when they are sewn
    by hand. A stitch that would leave the cloth moves less, or not at all."""
    mesh = obj.data
    if linked_data_refusal([obj]) or len(mesh.vertices) % stitches.POINTS:
        return                      # another file's, or its mesh was changed: it is no row any more
    rest = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", rest)
    rest = rest.reshape(-1, stitches.POINTS, 3).astype(np.float64)
    per_unit, corners = _pattern(scene, piece)[:2]
    rest[..., :2] /= per_unit
    loose = np.ones(max(len(rest) - 1, 0))
    while True:
        move = stitches.by_hand(rest, seed, loose)
        off = (_off_cloth(corners, (rest + move)[..., :2]) > 1e-6).any(axis=1)
        held = loose * (off[1:] | off[:-1])
        if not held.any():
            break
        loose = np.where(held > 0.3, 0.5 * loose, np.where(held > 0.0, 0.0, loose))
    move[..., :2] *= per_unit
    told = mesh.attributes.new(fasten_ops.BY_HAND, "FLOAT_VECTOR", "POINT")
    told.data.foreach_set("vector", move.astype(np.float32).ravel())


@fasten_ops.reads_once()
def topstitch(scene, piece, runs=None, path=None, offset=None, length=LENGTH, gap=GAP, thread=THREAD, name="",
              material=None, inside=None, lift=None, line=None, seam=None) -> dict:
    """Lay a row of stitches on *piece* beside *runs*, lists of its vertices in
    order, along its seam of the name *seam*, along *path*, points ``(u, v)`` of its pattern, or on its stitch line
    of the name *line*, all of them for ``ALL``. Along a cut edge it
    is *offset* inside the cloth, elsewhere to the left. Left out, a path or line
    has no offset. *lift* is as in ``fasten``. The *name* of a row that is there makes that one again. Raises
    ValueError and changes nothing when refused."""
    if sum(given is not None for given in (runs, seam, path, line)) != 1:
        raise ValueError("Give one of runs, a seam, a path and a stitch line")
    stitches.check_sizes(thread=thread, length=length, gap=gap, **({} if offset is None else {"offset": offset}))
    asked = {"runs": [[int(v) for v in run] for run in runs]} if runs is not None else \
        {"seam": seam} if seam is not None else \
        {"path": [[float(v) for v in p] for p in path]} if path is not None else {"stitch_line": line}
    if offset is not None:
        asked["offset"] = offset
    if seam is not None:
        runs = runs_of_seam(scene, piece, seam)
    told = None
    if line is not None:
        rows, told = along_line(scene, piece, line, thread, offset or 0.0, length, gap)
    elif runs is not None:
        rows = beside_runs(scene, piece, runs, OFFSET if offset is None else offset, length, gap)
    else:
        rows = along_path(scene, piece, path, offset or 0.0, length, gap)
    done = _lay(scene, piece, rows, thread, name, material, inside, lift, told)
    return _keep(scene, done, "topstitch", inside, lift, **asked, length=length, gap=gap, thread=thread)


@fasten_ops.reads_once()
def bar_tack(scene, piece, a, b, width=BAR, thread=THREAD, name="", material=None, inside=None,
             lift=None) -> dict:
    """Lay a bar tack on *piece*, a dense zigzag *width* wide from *a* to *b*,
    points ``(u, v)`` of its pattern. Otherwise as :func:`topstitch`."""
    stitches.check_sizes(width=width, thread=thread)
    done = _lay(scene, piece, bar(scene, piece, a, b, width, thread), thread, name, material, inside, lift, close=True)
    return _keep(scene, done, "bar_tack", inside, lift, a=list(a), b=list(b), width=width, thread=thread)


@fasten_ops.reads_once()
def buttonhole(scene, piece, a, b, eye=True, width=LIP, thread=THREAD, name="", material=None, inside=None,
               lift=None) -> dict:
    """Draw a worked buttonhole on *piece* from *a*, where its button sits, to *b*,
    points ``(u, v)`` of its pattern: threads side by side round a slit that is a little open
    and dark, with a round *eye* at *a* or a bar, and a bar at *b*. *width* is that of the
    threads on one side. The cloth is not cut. Otherwise as :func:`topstitch`."""
    seam_ops._require_writable(scene)
    stitches.check_sizes(width=width, thread=thread)
    if width < 2.0 * thread:
        raise ValueError(iface_("The threads beside the slit are at least two threads long"))
    (ax, ay), (bx, by) = _points(scene, piece, [a, b])
    long = float(np.hypot(bx - ax, by - ay))
    if long < buttonholes.least(width, eye):
        raise ValueError(iface_("The buttonhole is too short. With threads of this width it is at least {length} long").format(
            length=bpy.utils.units.to_string("METRIC", "LENGTH", buttonholes.least(width, eye), precision=4)))
    held = _held(scene, name, HOLE)
    name = name or iface_("{piece} Buttonhole").format(piece=piece.name)
    verts, faces, dark, move = buttonholes.worked(long, eye, width, thread, zlib.crc32(f"{name} {ax:.4f} {ay:.4f}".encode()))
    way = np.array([[bx - ax, by - ay], [ay - by, bx - ax]]) / long
    verts[:, :2] = verts[:, :2] @ way + (ax, ay)
    move[:, :2] = move[:, :2] @ way
    per_unit, corners = _pattern(scene, piece)[:2]
    if (_off_cloth(corners, verts[:, :2]) > 1e-6).any():
        raise ValueError(iface_("The buttonhole does not fit there: part of it would lie beside '{name}'").format(name=piece.name))
    verts[:, :2] *= per_unit
    move[:, :2] *= per_unit
    mesh = _mesh(name, verts, faces)
    own = held.data.materials[0] if held is not None and held.data.materials else None
    mesh.materials.append(material if material is not None else own)
    mesh.materials.append(_dark())
    mesh.polygons.foreach_set("material_index", dark.astype(np.int32))
    mesh.attributes.new(fasten_ops.BY_HAND, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", move.astype(np.float32).ravel())
    obj, done = _fastened(scene, piece, mesh, held, HOLE, inside, lift)
    return _keep(scene, {"object": obj.name, "piece": done["piece"], "length": round(long, 6)}, "buttonhole",
                 inside, lift, a=list(a), b=list(b), eye=bool(eye), width=width, thread=thread)


def _dark():
    """The material of the slit of a buttonhole, one for the file."""
    for held in bpy.data.materials:
        if held.get(HOLE) and held.library is None:
            return held
    dark = bpy.data.materials.new("Buttonhole Slit")
    dark[HOLE] = True
    dark.diffuse_color = (0.02, 0.02, 0.02, 1.0)
    dark.use_nodes = True
    shader = next(node for node in dark.node_tree.nodes if node.bl_idname == "ShaderNodeBsdfPrincipled")
    for key, value in (("Base Color", (0.02, 0.02, 0.02, 1.0)), ("Roughness", 1.0), ("Specular IOR Level", 0.0)):
        shader.inputs[key].default_value = value
    return dark


def _held(scene, name, mark):
    """The object *name* that is to be made again, or None."""
    held = scene.objects.get(name) if name else None
    if held is not None and mark not in held:
        kind = "'{name}' is there already and is no row of stitches" if mark == MARK else "'{name}' is there already and is no buttonhole"
        raise ValueError(iface_(kind).format(name=name))
    return held


def _mesh(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
    return mesh


def _lay(scene, piece, rows, thread, name, material, inside, lift, told=None, close=False) -> dict:
    """Make the object that holds *rows* and fasten it to *piece*. *told*: the
    stitch line it is on (``LINE``). *close*: it is close work, as a bar tack."""
    seam_ops._require_writable(scene)
    verts, faces, off_cloth = _drawn(scene, piece, rows, thread, close)
    held = _held(scene, name, MARK)
    mesh = _mesh(name or iface_("{piece} Stitches").format(piece=piece.name), verts, faces)
    if material is None and held is not None and held.data.materials:
        material = held.data.materials[0]
    if material is not None:
        mesh.materials.append(material)
    obj, done = _fastened(scene, piece, mesh, held, MARK, inside, lift)
    if told is not None:
        obj[LINE] = json.dumps(told)
    elif LINE in obj:
        del obj[LINE]
    if finished_ops.finished_view(scene, piece) is not None:
        dent_ops.paint()
    return {"object": obj.name, "piece": done["piece"], "stitches": len(verts) // stitches.POINTS,
            "off_cloth": off_cloth}


def _fastened(scene, piece, mesh, held, mark, inside, lift) -> tuple:
    """``(object, what fasten answers)``: *mesh* on *piece*, in the object *held* or a
    new one with *mark*. When it is refused, all is as before."""
    obj, was = held, held.data if held is not None else None
    if obj is None:
        obj = bpy.data.objects.new(mesh.name, mesh)
        obj[mark] = True
        scene.collection.objects.link(obj)
    else:
        obj.data = mesh
    try:
        done = fasten_ops.fasten(scene, obj, piece, lift=lift, inside=inside, bend=True)
    except ValueError:
        if held is None:
            bpy.data.objects.remove(obj)
        else:
            obj.data = was
        bpy.data.meshes.remove(mesh)
        raise
    if was is not None and was.users == 0:
        bpy.data.meshes.remove(was)
    return obj, done


def _off_cloth(corners, spots) -> np.ndarray:
    """How far each of *spots* ``(..., 2)`` is from the triangles *corners*
    ``(T, 3, 2)`` of a pattern, infinite where none is near."""
    flat = spots.reshape(-1, 2)
    near = corners[_beside_spots(corners, flat)]
    if not len(near):
        return np.full(spots.shape[:-1], np.inf)
    # Each triangle at its own corners: a vertex on a seam of the UV map has two places.
    cloth = BVHTree.FromPolygons([(*p, 0.0) for p in near.reshape(-1, 2).tolist()],
                                 np.arange(3 * len(near)).reshape(-1, 3).tolist())
    return np.array([cloth.find_nearest(Vector((*spot, 0.0)))[3] for spot in flat.tolist()]).reshape(spots.shape[:-1])


# Cells to a side of the raster that tells which triangles lie by the stitches.
_RASTER = 256


def _beside_spots(corners, spots) -> np.ndarray:
    """The triangles of *corners* that can touch one of *spots* ``(N, 2)``: all
    that do, and few others. A row of stitches lies on a small part of a piece,
    and a tree of all its triangles takes far longer to build than to ask."""
    if not len(spots):
        return np.empty(0, dtype=np.int64)
    a, b, c = (corners[:, k] for k in range(3))
    # The tree holds 32-bit floats, so a spot may meet a triangle by a rounding.
    slack = 1e-5 + 1e-6 * float(np.abs(spots).max())
    origin = spots.min(axis=0)
    size = max(float(np.ptp(spots, axis=0).max()) / _RASTER, slack)
    held = np.zeros((_RASTER + 1, _RASTER + 1), dtype=np.int64)
    at = np.minimum(((spots - origin) / size).astype(np.int64), _RASTER - 1)
    held[at[:, 0] + 1, at[:, 1] + 1] = 1
    held = held.cumsum(axis=0).cumsum(axis=1)       # how many cells are taken below and to the left
    low, high = (np.clip(np.floor((edge - origin) / size) + step, 0, _RASTER).astype(np.int64)
                 for edge, step in ((np.minimum(np.minimum(a, b), c) - slack, 0), (np.maximum(np.maximum(a, b), c) + slack, 1)))
    taken = held[high[:, 0], high[:, 1]] - held[low[:, 0], high[:, 1]] - held[high[:, 0], low[:, 1]] + held[low[:, 0], low[:, 1]]
    return np.flatnonzero(taken)


def _selected(obj) -> list:
    """The selected vertices of *obj* in Edit Mode."""
    import bmesh  # pyright: ignore

    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.index_update()
    return [v.index for v in bm.verts if v.select]


def _picked(obj) -> list:
    """The selected vertices of *obj* in the order they were clicked; none when
    some were selected otherwise, which leaves no order."""
    import bmesh  # pyright: ignore

    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.index_update()
    order = [v.index for v in bm.select_history if isinstance(v, bmesh.types.BMVert) and v.select]
    return order if set(order) == set(_selected(obj)) else []


def places(scene, piece, vertices) -> list:
    """Where *vertices* are on the pattern of *piece*, as ``(u, v)``."""
    per_unit, _corners, flat, _tri = _pattern(scene, piece)
    return (flat[vertices] * per_unit).tolist()


# [node] topstitch, topstitch.runs, topstitch.offset, topstitch.length, topstitch.gap, topstitch.thread
# [feature] op:object.tailor_topstitch
@refuse_when_unavailable
class OBJECT_OT_TailorTopstitch(SteppedOperator, Operator):
    """Lay a row of stitches beside the selected edges, or straight from vertex to vertex in the order they were selected. Along a cut edge it runs inside the cloth. It is drawn on the cloth and takes no part in the simulation"""

    bl_idname = "object.tailor_topstitch"
    bl_label = "Topstitch"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_TailorTopstitch.offset
    offset: FloatProperty(
        name="Offset", default=OFFSET, soft_min=-0.05, soft_max=0.05, unit="LENGTH", precision=4, step=0.05,
        description="How far the row is from the edges",
    )  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorTopstitch.length
    length: FloatProperty(
        name="Stitch Length", default=LENGTH, min=0.0005, soft_max=0.02, unit="LENGTH", precision=4, step=0.05,
        description="Length of one stitch. It is fitted a little, so that whole stitches fill the row",
    )  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorTopstitch.gap
    gap: FloatProperty(
        name="Stitch Gap", default=GAP, min=0.0, soft_max=0.02, unit="LENGTH", precision=4, step=0.05,
        description="Space between two stitches",
    )  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorTopstitch.thread
    thread: FloatProperty(
        name="Thread", default=THREAD, min=0.00005, soft_max=0.003, unit="LENGTH", precision=5, step=0.01,
        description="Diameter of the thread",
    )  # pyright: ignore

    @classmethod
    def poll(cls, context):
        obj = selection.active_object(context)
        if obj is None or obj.type != "MESH" or selection.mode(context) != "EDIT_MESH":
            cls.poll_message_set("In Edit Mode, select the edges to stitch beside, or vertices to stitch between")
            return False
        return seam_ops._poll(cls)

    def steps(self, context, job):
        obj = selection.active_object(context)
        runs = [seam_ops.seam_chain(*run) for run in seam_ops.chains_from_selection(obj)]
        chosen = [] if runs else _picked(obj)
        if not runs and len(chosen) < 2:
            # [feature] msg:OBJECT_OT_TailorTopstitch.select_the_edges_to_stitch_beside
            speaker(self).report({"ERROR"}, iface_("Select the edges to stitch beside, or vertices one after another"))
            return {"CANCELLED"}
        ready = yield from ready_steps(context.scene, obj)
        try:
            with ready:
                along = {"runs": runs} if runs else {"path": places(context.scene, obj, chosen)}
                done = topstitch(context.scene, obj, **along, offset=self.offset, length=self.length, gap=self.gap,
                                 thread=self.thread)
        except ValueError as exc:
            return seam_ops._fail(speaker(self), exc)
        # [feature] msg:OBJECT_OT_TailorTopstitch.topstitched_with_stitches
        speaker(self).report({"INFO"}, iface_("Topstitched '{piece}' with {count} stitches").format(
            piece=done["piece"], count=done["stitches"]))
        return {"FINISHED"}


# [node] bar_tack, bar_tack.width, bar_tack.thread, bar_tack.vertices
# [feature] op:object.tailor_bar_tack
@refuse_when_unavailable
class OBJECT_OT_TailorBarTack(SteppedOperator, Operator):
    """Lay a bar tack from one of the two selected vertices to the other: a dense zigzag, as at the corners of a pocket. It is drawn on the cloth and takes no part in the simulation"""

    bl_idname = "object.tailor_bar_tack"
    bl_label = "Bar Tack"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_TailorBarTack.width
    width: FloatProperty(
        name="Width", default=BAR, min=0.0001, soft_max=0.01, max=1.0, unit="LENGTH", precision=4, step=0.05,
        description="How wide the zigzag is",
    )  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorBarTack.thread
    thread: FloatProperty(
        name="Thread", default=THREAD, min=0.00005, soft_max=0.003, unit="LENGTH", precision=5, step=0.01,
        description="Diameter of the thread",
    )  # pyright: ignore

    @classmethod
    def poll(cls, context):
        obj = selection.active_object(context)
        if obj is None or obj.type != "MESH" or selection.mode(context) != "EDIT_MESH":
            cls.poll_message_set("In Edit Mode, select the two ends of the bar tack")
            return False
        return seam_ops._poll(cls)

    def steps(self, context, job):
        obj = selection.active_object(context)
        ends = _selected(obj)
        if len(ends) != 2:
            # [feature] msg:OBJECT_OT_TailorBarTack.select_two_vertices_the_ends_of
            speaker(self).report({"ERROR"}, iface_("Select two vertices, the ends of the bar tack"))
            return {"CANCELLED"}
        ready = yield from ready_steps(context.scene, obj)
        try:
            with ready, fasten_ops.reads_once():
                done = bar_tack(context.scene, obj, *places(context.scene, obj, ends), self.width, self.thread)
        except ValueError as exc:
            return seam_ops._fail(speaker(self), exc)
        # [feature] msg:OBJECT_OT_TailorBarTack.bar_tack_on
        speaker(self).report({"INFO"}, iface_("Bar tack on '{piece}'").format(piece=done["piece"]))
        return {"FINISHED"}


# [node] buttonhole, buttonhole.eye, buttonhole.width, buttonhole.thread, buttonhole.vertices
# [feature] op:object.tailor_buttonhole
@refuse_when_unavailable
class OBJECT_OT_TailorButtonhole(SteppedOperator, Operator):
    """Draw a worked buttonhole from the vertex selected first, where the button sits, to the second. It is drawn on the cloth, which is not cut, and takes no part in the simulation"""

    bl_idname = "object.tailor_buttonhole"
    bl_label = "Buttonhole"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_TailorButtonhole.eye
    eye: BoolProperty(
        name="Eye", default=True,
        description="Begin with a round eye, as on a coat or jacket. Off, a bar closes both ends, as on a shirt",
    )  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorButtonhole.width
    width: FloatProperty(
        name="Width", default=LIP, min=0.0001, soft_max=0.01, max=1.0, unit="LENGTH", precision=4, step=0.05,
        description="How far the threads reach on each side of the slit",
    )  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorButtonhole.thread
    thread: FloatProperty(
        name="Thread", default=THREAD, min=0.00005, soft_max=0.003, unit="LENGTH", precision=5, step=0.01,
        description="Diameter of the thread",
    )  # pyright: ignore

    @classmethod
    def poll(cls, context):
        obj = selection.active_object(context)
        if obj is None or obj.type != "MESH" or selection.mode(context) != "EDIT_MESH":
            cls.poll_message_set("In Edit Mode, click the place of the button, then the other end of the buttonhole")
            return False
        return seam_ops._poll(cls)

    def steps(self, context, job):
        obj = selection.active_object(context)
        ends = _picked(obj)
        if len(ends) != 2:
            # [feature] msg:OBJECT_OT_TailorButtonhole.click_two_vertices_the_place_of
            speaker(self).report({"ERROR"}, iface_("Click two vertices, the place of the button first"))
            return {"CANCELLED"}
        ready = yield from ready_steps(context.scene, obj)
        try:
            with ready, fasten_ops.reads_once():
                done = buttonhole(context.scene, obj, *places(context.scene, obj, ends), self.eye, self.width, self.thread)
        except ValueError as exc:
            return seam_ops._fail(speaker(self), exc)
        speaker(self).report({"INFO"}, iface_("Buttonhole on '{piece}'").format(piece=done["piece"]))
        return {"FINISHED"}


# [node] topstitch, topstitch.stitch_line, topstitch.offset, topstitch.length, topstitch.gap, topstitch.thread, action.topstitch
# [feature] op:object.stitch_line_thread
@refuse_when_unavailable
class OBJECT_OT_StitchLineThread(SteppedOperator, stitch_line_ops._RowOperator):
    """Show the thread of this line as stitches on the cloth, or take them off again. They lie on the line and go with it, also in the finished view"""

    bl_idname = "object.stitch_line_thread"
    bl_label = "Show Thread"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_StitchLineThread.length
    length: FloatProperty(
        name="Stitch Length", default=LENGTH, min=0.0005, soft_max=0.02, unit="LENGTH", precision=4, step=0.05,
        description="Length of one stitch. It is fitted a little, so that whole stitches fill the row",
    )  # pyright: ignore
    # [feature] prop:OBJECT_OT_StitchLineThread.gap
    gap: FloatProperty(
        name="Stitch Gap", default=GAP, min=0.0, soft_max=0.02, unit="LENGTH", precision=4, step=0.05,
        description="Space between two stitches",
    )  # pyright: ignore
    # [feature] prop:OBJECT_OT_StitchLineThread.thread
    thread: FloatProperty(
        name="Thread", default=THREAD, min=0.00005, soft_max=0.003, unit="LENGTH", precision=5, step=0.01,
        description="Diameter of the thread",
    )  # pyright: ignore

    @classmethod
    def poll(cls, context):
        if not super().poll(context):
            return False
        obj = stitch_line_ops.piece(context)
        if not fasten_ops.has_pattern(obj) and not threads_of(context.scene, obj):
            cls.poll_message_set("The stitches need a UV map that lays the cloth flat. Unwrap it first")
            return False
        return True

    def steps(self, context, job):
        obj, item = self.row(context)
        if item is None:
            return {"CANCELLED"}
        shown = threads_of(context.scene, obj, item)
        if shown:
            for one in shown:
                bpy.data.objects.remove(one)
            return {"FINISHED"}
        name = item.name
        ready = yield from ready_steps(context.scene, obj)
        try:
            with ready:
                topstitch(context.scene, obj, line=name, length=self.length, gap=self.gap, thread=self.thread)
        except ValueError as exc:
            return seam_ops._fail(speaker(self), exc)
        return {"FINISHED"}


_CLASSES = (OBJECT_OT_TailorTopstitch, OBJECT_OT_TailorBarTack, OBJECT_OT_TailorButtonhole, OBJECT_OT_StitchLineThread)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    from ..ui.dynamics.utils import unregister_classes

    unregister_classes(_CLASSES)
