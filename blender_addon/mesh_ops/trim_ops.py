# File: trim_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A simulated trimming: a button, a buckle or a zip pull that takes part in the
# simulation. It is a rigid body of a PDRD group, sewn to the cloth at a few
# points. It starts where Fasten puts it, and what it takes to put it back
# there is kept on the object. The stitches are worked out when the scene is
# sent, from the place of each on the pattern of the piece.

import json
import math

from contextlib import contextmanager

import bmesh  # pyright: ignore
import bpy  # pyright: ignore
import numpy as np

from mathutils import Matrix, Vector  # pyright: ignore
from mathutils.bvhtree import BVHTree  # pyright: ignore

from ..core.utils import SIMULATED_TRIM_KEY as KEY
from ..core.utils import TRIM_FIRST_KEY as FIRST
from ..core.utils import get_id_fcurves
from ..core.uuid_registry import get_object_by_uuid, get_object_uuid, get_or_create_object_uuid
from ..i18n.text import iface_
from ..models.groups import has_addon_data, iterate_active_object_groups
from . import fasten_ops, seam_ops, tack_ops

# kg per cubic meter.
MATERIALS = {"plastic": 1300.0, "horn": 1300.0, "corozo": 1350.0, "brass": 8500.0}
STIFFNESS = 1.0
THREAD_MAX = 0.1    # meters
# How far a new trimming rests above the cloth, over the contact gap.
LIFT = 0.001
# The least a group's Contact Gap holds; a smaller one would be stored as this.
GAP = 0.001


def held(obj):
    """The record of a simulated *obj*, or None."""
    text = obj.get(KEY)
    return json.loads(text) if text else None


def simulated(scene) -> list:
    return [obj for obj in scene.objects if KEY in obj]


def _group_of(scene, obj):
    uid = get_object_uuid(obj)
    for group in iterate_active_object_groups(scene):
        if uid and any(item.uuid == uid for item in group.assigned_objects):
            return group
    return None


def _cubic_meters(obj) -> float:
    """Cubic meters of a closed *obj*, in the size it has."""
    mesh = bmesh.new()
    try:
        mesh.from_mesh(obj.data)
        if not mesh.faces or any(not edge.is_manifold for edge in mesh.edges):
            raise ValueError(iface_("'{name}' is not a closed mesh, so it has no weight. Give it a thickness").format(name=obj.name))
        volume = abs(mesh.calc_volume(signed=True))
    finally:
        mesh.free()
    return float(volume * abs(np.prod(obj.matrix_world.to_scale())))


def _placed(obj, depsgraph) -> Matrix:
    """The world matrix that puts *obj* where its Fasten modifier draws it."""
    bpy.context.view_layer.update()
    shown = obj.evaluated_get(depsgraph)
    scale = np.array(obj.matrix_world.to_scale())
    own = np.empty(3 * len(obj.data.vertices))
    obj.data.vertices.foreach_get("co", own)
    drawn = np.empty(3 * len(shown.data.vertices))
    shown.data.vertices.foreach_get("co", drawn)
    if len(own) != len(drawn):
        raise ValueError(iface_("A modifier of '{name}' changes its vertices. Apply it first").format(name=obj.name))
    world = np.array(shown.matrix_world)
    full = _motion(own.reshape(-1, 3) * scale, drawn.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3])
    full[:3, :3] *= scale
    return Matrix(full.tolist())


def _motion(own, drawn) -> np.ndarray:
    """The 4 by 4 turn and shift that takes the points *own* to *drawn*."""
    a, b = own - own.mean(axis=0), drawn - drawn.mean(axis=0)
    u, _s, vt = np.linalg.svd(a.T @ b)
    full = np.eye(4)
    full[:3, :3] = turn = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    full[:3, 3] = drawn.mean(axis=0) - turn @ own.mean(axis=0)
    return full


# --------------------------------------------------------------------------
# A start from a solved frame (ui/dynamics/start_frame_ops)
# --------------------------------------------------------------------------


def start_frame(obj):
    """The Blender frame the simulated *obj* starts from, or None at its first start."""
    return json.loads(obj[FIRST])["frame"] if FIRST in obj else None


def move_refusal(obj) -> str:
    """Why the simulated *obj* cannot be put to another place, or ""."""
    if get_id_fcurves(obj) or any(not c.mute for c in obj.constraints):
        return iface_("Keyframes or a constraint place '{name}', so it cannot start from a solved frame. Remove them first").format(
            name=obj.name)
    return ""


def start_at(obj, points, sent, frame, known) -> None:
    """Start the simulated *obj* at *points*, the solved ones, local to the world
    matrix *sent* it had in that solve. Its mesh stays. *known* says whether the
    place it has now is its first."""
    own = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
    obj.data.vertices.foreach_get("co", own)
    world = np.array(sent, dtype=np.float64)
    own, solved = (p.reshape(-1, 3).astype(np.float64) @ world[:3, :3].T + world[:3, 3] for p in (own, points))
    record, now = held(obj), obj.matrix_world.copy()
    if FIRST in obj:
        first = json.loads(obj[FIRST])
    else:
        first = {"place": [value for row in obj.matrix_basis for value in row], "before": record["before"]} if known else None
    obj.matrix_world = Matrix((_motion(own, solved) @ world).tolist())
    if first is not None:
        obj[FIRST] = json.dumps({**first, "frame": int(frame)})
    if record["settings"] is None:
        # Never fastened: with Simulate off it stays at the cloth.
        bpy.context.view_layer.update()
        before = obj.matrix_world @ now.inverted() @ _matrix(record["before"])
        obj[KEY] = json.dumps({**record, "before": [value for row in before for value in row]})


def back_to_first(obj) -> None:
    """Put the simulated *obj* back to where it first started."""
    first = json.loads(obj.pop(FIRST))
    obj.matrix_basis = _matrix(first["place"])
    obj[KEY] = json.dumps({**held(obj), "before": first["before"]})


def _matrix(values) -> Matrix:
    return Matrix([values[4 * i:4 * i + 4] for i in range(4)])


def _sewing_points(obj, count, towards) -> list:
    """*count* vertices of *obj* on the side that lies on the cloth, well apart.
    *towards* is the object's own direction to the cloth."""
    co = np.empty(3 * len(obj.data.vertices))
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) * np.array(obj.matrix_world.to_scale())
    depth = co @ towards
    near = np.flatnonzero(depth >= depth.max() - max(0.25 * np.ptp(depth), 1e-6))
    middle = 0.5 * (co.min(axis=0) + co.max(axis=0))
    flat = co - np.outer(depth, towards)
    middle -= towards * (middle @ towards)
    reach = np.linalg.norm(flat[near] - middle, axis=1)
    # Halfway out, as the holes of a button are.
    first = near[np.argmin(np.abs(reach - 0.5 * reach.max()))]
    picked = [int(first)]
    inner = near[reach <= 0.75 * reach.max() + 1e-9]
    pool = inner if len(inner) >= count else near
    while len(picked) < min(count, len(pool)):
        apart = np.min([np.linalg.norm(flat[pool] - flat[p], axis=1) for p in picked], axis=0)
        picked.append(int(pool[np.argmax(apart)]))
    return picked


def _group_for(density, gap):
    """The PDRD group of simulated trimmings of *density* and contact gap."""
    from ..ops.api.solver import solver

    name = f"Trims {density:g} kg/m3, gap {gap * 1e3:g} mm"
    group = next((g for g in solver.get_groups() if g.name == name and g.param.pdrd_density == density
                  and abs(g.param.contact_gap - gap) < 1e-7), None)
    if group is None:
        group = solver.create_group(name, "PDRD")
        group.param.pdrd_density = density
        group.param.use_group_bounding_box_diagonal = False
        group.param.contact_gap = gap
    return group


def _near_places(scene, piece, points) -> list:
    """The place on the pattern of *piece* nearest to each of the world
    *points*."""
    cloth = tack_ops._Piece(scene, piece)
    uv, world = cloth.uv, cloth.world
    tree = BVHTree.FromPolygons(world.tolist(), cloth.tri.tolist())
    places = []
    for point in points:
        near, _normal, face, _distance = tree.find_nearest(Vector(point))
        places.append(tack_ops.uv_at(near, world[cloth.tri[face]], uv[face]))
    return places


@contextmanager
def _unsewn(obj):
    """The simulated *obj* as it was before it was sewn, so that it can be
    placed anew. Its group is kept, and a refusal leaves all as it was."""
    text, first, placed = obj[KEY], obj.get(FIRST), obj.matrix_world.copy()
    obj.matrix_world = _matrix(held(obj)["before"])
    del obj[KEY]
    obj.pop(FIRST, None)
    try:
        yield
    except ValueError:
        fasten_ops.release(obj)
        obj.matrix_world = placed
        obj[KEY] = text
        if first is not None:
            obj[FIRST] = first
        raise


def _leave_group(scene, obj) -> None:
    from ..ops.api.solver import solver

    group = _group_of(scene, obj)
    if group is not None:
        solver.get_group(group.uuid).remove(obj.name)


@fasten_ops.reads_once()        # of the cloth; the trimming alone is changed
def start(scene, obj, piece=None, at=None, *, grams=None, material=None, tacks=4, points=None, also=None,
          strength=None, gap=None, thread=None, lift=None, turn=None, inside=None, keep_place=False) -> dict:
    """Make *obj*, fastened to *piece* or fastened now, take part in the
    simulation. With *keep_place* it stays where the object itself is, and each
    sewing point is held by the cloth nearest to it. *thread* is how long each
    stitch is in meters: 0 as short as a seam's, None as long as the point is
    from the cloth at the start. Raises ValueError and
    changes nothing when refused."""
    if obj.type != "MESH":
        raise ValueError(iface_("Only a mesh can be simulated: '{name}' is a {kind}").format(name=obj.name, kind=obj.type.lower()))
    # Refused before anything is changed: a trimming that is simulated already
    # is taken off its stitches below.
    if material is not None and material not in MATERIALS:
        raise ValueError(iface_("Unknown material '{name}'").format(name=material))
    for chosen in [points or []] + [vertices for _other, vertices in also or []]:
        if any(not 0 <= v < len(obj.data.vertices) for v in chosen):
            raise ValueError(iface_("'{name}' has no such vertex").format(name=obj.name))
    for other, _vertices in also or []:
        if not seam_ops._is_shell(scene, other):
            raise ValueError(iface_("'{name}' is not in a Shell group").format(name=other.name))
    if tacks < 1:
        raise ValueError(iface_("A trimming needs at least one tack"))
    if thread is not None:
        thread = _thread(thread)
    was = held(obj)
    asked = dict(grams=grams, material=material, tacks=tacks, points=points, also=also, strength=strength,
                 gap=gap, thread=thread, lift=lift, turn=turn, inside=inside, keep_place=keep_place)
    if was is None:
        return _start(scene, obj, piece, at, **asked)
    if grams is None and material is None:
        asked["grams"], asked["material"] = was["grams"], was["material"]
    asked["strength"] = was["strength"] if strength is None else strength
    # A record may name less than its group could hold, which is what ran.
    asked["gap"] = max(was["gap"], GAP) if gap is None else gap
    asked["thread"] = was.get("thread") if thread is None else thread
    with _unsewn(obj):
        _refasten(scene, obj, was, resew=True)
        return _start(scene, obj, piece, at, resew=True, **asked)


def _start(scene, obj, piece, at, *, grams, material, tacks, points, also, strength, gap, thread, lift, turn,
           inside, keep_place, resew=False) -> dict:
    mod = fasten_ops.modifier(obj)
    if piece is None:
        piece = fasten_ops.setting(obj, "Piece") if mod is not None else None
    if piece is None:
        raise ValueError(iface_("Fasten '{name}' to a piece first, or name the piece").format(name=obj.name))
    if not seam_ops._is_shell(scene, piece):
        raise ValueError(iface_("'{name}' is not in a Shell group").format(name=piece.name))
    if not resew and _group_of(scene, obj) is not None:
        raise ValueError(iface_("'{name}' is in a group already").format(name=obj.name))
    if mod is not None and fasten_ops.setting(obj, "Bend"):
        raise ValueError(iface_("'{name}' bends with the cloth, and a simulated trimming is rigid").format(name=obj.name))
    if _loose_edges(obj):
        raise ValueError(iface_("'{name}' has edges without faces, which a rigid body cannot take").format(name=obj.name))
    strength = STIFFNESS if strength is None else float(strength)
    gap = GAP if gap is None else float(gap)
    volume = _cubic_meters(obj)
    density = grams * 1e-3 / volume if grams is not None else MATERIALS[material or "plastic"]
    density = float(f"{density:.4g}")
    before = [value for row in obj.matrix_world for value in row]
    if keep_place:
        if at is not None or lift is not None or turn is not None or inside is not None:
            raise ValueError(iface_("With Keep Place the object stays where it is: give no place, lift, turn or side"))
        return _keep(scene, obj, piece, before, density, points=points, tacks=tacks, also=also,
                     strength=strength, gap=gap, grams=grams, material=material, thread=thread)
    before_fastening = fasten_ops.snapshot(obj)
    if lift is None:
        lift = max(fasten_ops.setting(obj, "Lift"), LIFT) if mod is not None else LIFT
    fasten_ops.fasten(scene, obj, piece, at, lift=lift, turn=turn, inside=inside, bend=False, resew=resew)
    settings = {key: fasten_ops.setting(obj, key) for key in ("Lift", "Turn", "Inside")}
    settings["At"] = list(fasten_ops.setting(obj, "At")[:2])
    try:
        per = np.array(fasten_ops.setting(obj, "Per Unit")[:2])
        turned = settings["Turn"]
        placed = _placed(obj, bpy.context.evaluated_depsgraph_get())
        # The object's +z points away from the cloth, on either side of it.
        picked = [int(v) for v in points] if points else _sewing_points(obj, int(tacks), np.array([0.0, 0.0, -1.0]))
        c, s = math.cos(turned), math.sin(turned)
        spin = np.array([[c, -s], [s, c]])
        scale = np.array(obj.matrix_world.to_scale())[:2]
        cloth = tack_ops._Piece(scene, piece)
        sewn = []
        for vertex in picked:
            xy = np.array(obj.data.vertices[vertex].co[:2]) * scale
            spot = np.array(settings["At"]) + (spin @ xy) * per
            if cloth.find([tuple(spot)])[2][0] < -1e-3:
                raise ValueError(iface_("A sewing point of '{name}' is past the edge of '{piece}'").format(
                    name=obj.name, piece=piece.name))
            sewn.append([vertex, float(spot[0]), float(spot[1])])
        holds = [[get_or_create_object_uuid(piece), sewn]]
        # A further piece is held where it is nearest to the vertex.
        for other, vertices in also or []:
            where = [placed @ Vector(np.array(obj.data.vertices[v].co)) for v in vertices]
            # *placed* holds the scale already.
            spots = _near_places(scene, other, where)
            holds.append([get_or_create_object_uuid(other),
                          [[int(v), float(x), float(y)] for v, (x, y) in zip(vertices, spots)]])
    except ValueError:
        fasten_ops.restore(scene, obj, before_fastening)
        raise
    fasten_ops.release(obj)
    obj.matrix_world = placed
    return _sew(scene, obj, holds, density, strength=strength, gap=gap, before=before, settings=settings,
                grams=grams, material=material, thread=thread)


def sew(scene, obj, holds, *, strength=None, gap=None, thread=None, grams=None, material=None,
        fastened=None) -> dict:
    """Sew *obj*, where it is, at exactly the points *holds* names: a list of
    ``(piece, [[vertex, u, v], ...])``. This is what ``start`` recorded, put
    back. *fastened* is how it was fastened before, for ``stop``. Raises
    ValueError and changes nothing when refused."""
    if obj.type != "MESH":
        raise ValueError(iface_("Only a mesh can be simulated: '{name}' is a {kind}").format(name=obj.name, kind=obj.type.lower()))
    if material is not None and material not in MATERIALS:
        raise ValueError(iface_("Unknown material '{name}'").format(name=material))
    if thread is not None:
        thread = _thread(thread)
    for piece, points in holds:
        if not seam_ops._is_shell(scene, piece):
            raise ValueError(iface_("'{name}' is not in a Shell group").format(name=piece.name))
        if any(not 0 <= int(v) < len(obj.data.vertices) for v, _u, _v in points):
            raise ValueError(iface_("'{name}' has no such vertex").format(name=obj.name))
    group = _group_of(scene, obj)
    if group is not None and group.object_type != "PDRD":
        raise ValueError(iface_("'{name}' is in a group already").format(name=obj.name))
    strength = STIFFNESS if strength is None else float(strength)
    gap = GAP if gap is None else float(gap)
    if group is None:
        density = grams * 1e-3 / _cubic_meters(obj) if grams is not None else MATERIALS[material or "plastic"]
        _group_for(float(f"{density:.4g}"), gap).add(obj.name)
    fasten_ops.release(obj)
    obj[KEY] = json.dumps({
        "holds": [[get_or_create_object_uuid(piece), [[int(v), float(x), float(y)] for v, x, y in points]]
                  for piece, points in holds],
        "strength": strength, "gap": gap, "grams": grams, "material": material, "thread": thread,
        "before": [value for row in obj.matrix_world for value in row], "settings": fastened})
    return described(scene, obj)


def recorded(obj) -> dict:
    """What ``sew`` takes to put the stitches of the simulated *obj* back, with
    the pieces by name."""
    record = held(obj)
    holds = [(get_object_by_uuid(uid), points) for uid, points in record["holds"]]
    out = {"piece": holds[0][0].name, "points": holds[0][1], "stiffness": record["strength"], "gap": record["gap"]}
    if len(holds) > 1:
        out["also"] = [{"piece": piece.name, "points": points} for piece, points in holds[1:]]
    out.update({key: record[key] for key in ("thread", "grams", "material") if record.get(key) is not None})
    if record["settings"] is not None:
        out["fastened"] = record["settings"]
    return out


def _thread(length) -> float:
    if not 0.0 <= float(length) <= THREAD_MAX:
        raise ValueError(iface_("A thread is from 0 to {most} m long").format(most=THREAD_MAX))
    return float(length)


def set_thread(scene, obj, length) -> dict:
    """Give the stitches of the simulated *obj* a length, see ``start``."""
    record = held(obj)
    if record is None:
        raise ValueError(iface_("'{name}' is not simulated").format(name=obj.name))
    record["thread"] = None if length is None else _thread(length)
    obj[KEY] = json.dumps(record)
    return described(scene, obj)


def _keep(scene, obj, piece, before, density, *, points, tacks, also, strength, gap, **record) -> dict:
    """``start`` for an *obj* that stays where it is."""
    placed = obj.matrix_world.copy()
    own = [Vector(vertex.co) for vertex in obj.data.vertices]
    if points:
        picked = [int(v) for v in points]
    else:
        # The side that lies on the cloth is the one towards its nearest place.
        middle = sum(own, Vector()) / len(own)
        world = seam_ops._world_array(scene, piece)
        near = Vector(world[np.argmin(np.linalg.norm(world - np.array(placed @ middle), axis=1))])
        towards = np.array((placed.inverted() @ near - middle) * 1.0) * np.array(obj.matrix_world.to_scale())
        size = np.linalg.norm(towards)
        picked = _sewing_points(obj, int(tacks), towards / size if size > 0.0 else np.array([0.0, 0.0, -1.0]))
    holds = []
    for other, vertices in [(piece, picked)] + list(also or []):
        spots = _near_places(scene, other, [placed @ own[v] for v in vertices])
        holds.append([get_or_create_object_uuid(other),
                      [[int(v), float(x), float(y)] for v, (x, y) in zip(vertices, spots)]])
    mod = fasten_ops.modifier(obj)
    settings = None
    if mod is not None:
        settings = {key: fasten_ops.setting(obj, key) for key in ("Lift", "Turn", "Inside")}
        settings["At"] = list(fasten_ops.setting(obj, "At")[:2])
        fasten_ops.release(obj)
    return _sew(scene, obj, holds, density, strength=strength, gap=gap, before=before, settings=settings, **record)


def _sew(scene, obj, holds, density, *, strength, gap, **record) -> dict:
    group, old = _group_for(density, gap), _group_of(scene, obj)
    if old is not None and old.uuid != group.uuid:
        _leave_group(scene, obj)
    if old is None or old.uuid != group.uuid:
        group.add(obj.name)
    obj[KEY] = json.dumps({"holds": holds, "strength": strength, "gap": gap, **record})
    return described(scene, obj)


def _loose_edges(obj) -> bool:
    used = {key for face in obj.data.polygons for key in face.edge_keys}
    return any(edge.key not in used for edge in obj.data.edges)


def fastened_before(obj):
    """The piece :func:`stop` fastens the simulated *obj* to again, or None."""
    record = held(obj)
    return get_object_by_uuid(record["holds"][0][0]) if record["settings"] is not None else None


def _refasten(scene, obj, record, resew=False) -> dict:
    """Fasten *obj* as *record* says it was before it was sewn."""
    piece = get_object_by_uuid(record["holds"][0][0])
    if piece is None or record["settings"] is None:
        return {"object": obj.name, "piece": "", "simulate": False}
    settings = record["settings"]
    done = fasten_ops.fasten(scene, obj, piece, settings["At"], lift=settings["Lift"],
                             turn=settings["Turn"], bend=False, resew=resew)
    fasten_ops._set(obj, {"Inside": bool(settings["Inside"])})
    return {**done, "simulate": False}


def stop(scene, obj, then=None) -> dict:
    """Take *obj* out of the simulation, and fasten it again if it was. *then*
    places it anew, with ``resew`` given to ``fasten``: its ValueError leaves
    *obj* simulated, and else its answer is this one's."""
    record = held(obj)
    if record is None:
        raise ValueError(iface_("'{name}' is not simulated").format(name=obj.name))
    if then is None:
        _leave_group(scene, obj)
        obj.matrix_world = _matrix(record["before"])
        del obj[KEY]
        obj.pop(FIRST, None)
        return _refasten(scene, obj, record)
    with _unsewn(obj):
        _refasten(scene, obj, record, resew=True)
        done = then()
    _leave_group(scene, obj)
    return done


def described(scene, obj) -> dict:
    record = held(obj)
    pieces = [get_object_by_uuid(uid) for uid, _points in record["holds"]]
    names = [piece.name if piece is not None else "" for piece in pieces]
    group = _group_of(scene, obj)
    grams = round(group.pdrd_density * _cubic_meters(obj) * 1e3, 4) if group is not None else 0.0
    return {"object": obj.name, "piece": names[0], "also": names[1:], "simulate": True, "grams": grams,
            "material": record["material"] or "", "tacks": sum(len(points) for _uid, points in record["holds"]),
            "gap": round(group.contact_gap, 6) if group is not None else record["gap"],
            "stiffness": record["strength"], "thread": record.get("thread")}


def problem(scene, obj):
    """Why the simulated *obj* cannot be sent, or None."""
    record = held(obj)
    group = _group_of(scene, obj)
    if group is None or group.object_type != "PDRD":
        return iface_("'{name}' is simulated and is in no PDRD group. Turn Simulate off").format(name=obj.name)
    for uid, points in record["holds"]:
        piece = get_object_by_uuid(uid)
        if piece is None or not piece.users_scene or not seam_ops._is_shell(scene, piece):
            return iface_("the cloth '{name}' is sewn to is gone or is no Shell").format(name=obj.name)
        if max(vertex for vertex, _u, _v in points) >= len(obj.data.vertices):
            return iface_("'{name}' has a new mesh. Turn Simulate off and on").format(name=obj.name)
    return None


def encoded(scene) -> list:
    """The stitch entries of every simulated trimming."""
    out, read = [], {}
    if not has_addon_data(scene):
        return out
    for obj in simulated(scene):
        why = problem(scene, obj)
        if why:
            raise ValueError(why)
        record = held(obj)
        for uid, points in record["holds"]:
            cloth = tack_ops.piece_of(scene, get_object_by_uuid(uid), read)
            faces, weights, inside = cloth.find([(u, v) for _n, u, v in points])
            if inside.min() < -1e-3:
                raise ValueError(iface_("a sewing point of '{name}' is no longer on the pattern").format(name=obj.name))
            ind, w = [], []
            for (vertex, _u, _v), face, weight in zip(points, faces, weights):
                side = np.clip(weight, 0.0, 1.0)
                ind.append([vertex, vertex, vertex, *map(int, cloth.tri[face])])
                w.append([1.0, 0.0, 0.0, *map(float, side / side.sum())])
            entry = {"source_uuid": get_object_uuid(obj), "target_uuid": uid, "ind": ind, "w": w,
                     "stitch_stiffness": record["strength"]}
            thread = record.get("thread")
            # Without a length the solver derives a seam's from the contact gaps.
            if thread is None:
                entry["rest_length"] = "initial"
            elif thread > 0.0:
                entry["rest_length"] = thread
            out.append(entry)
    return out
