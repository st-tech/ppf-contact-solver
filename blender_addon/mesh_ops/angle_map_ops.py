# File: angle_map_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Making, changing, keying and sending Rest Angle Maps. The buttons, the MCP
# tools, the Python API and the node editor all end in the functions here.

import math
import random
import re

import numpy as np

import bmesh  # pyright: ignore
import bpy  # pyright: ignore

from bpy.props import IntProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore

from ..core import angle_maps, selection
from ..core.availability import refuse_when_unavailable
from ..core.limits import MAX_TIMELINE_FRAME
from ..core.linked_data import linked_object_action_refusal
from ..core.numpy_mesh_utils import SOLVED_FOLDS, loop_triangle_indices, loop_triangle_loops, solved_folds
from ..core.utils import get_id_fcurves, remove_id_curves, set_linear_keys
from ..i18n.text import iface_
from ..models import angle_maps as map_models
from ..models.enum_props import EnumProperty
from ..models.material_maps import keeps_folds
from . import fold_ops, seam_ops, stitch_line_ops

FIELDS = ("enabled", "source_type", "source_name", "strength", "height", "size", "seed", "elongation",
          "direction", "mask", "keep_folds")
_PATH = re.compile(r"ppf_angle_maps\[(\d+)\]\.(.*)")
# More angles than this in one payload would not be a map drawn by hand.
_MOST_VALUES = 50_000_000
# Random wrinkles need this many mean edges from one to the next, and get this
# many when no size is given.
_LEAST_EDGES, _FITTED_EDGES = 4.0, 5.0


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def find_map(obj, name) -> int:
    """The row of the map of *obj* called *name*. Raises ValueError."""
    for k, item in enumerate(obj.ppf_angle_maps):
        if item.name == name:
            return k
    names = ", ".join(item.name for item in obj.ppf_angle_maps) or "none"
    raise ValueError(f"'{obj.name}' has no rest angle map '{name}'; its maps are: {names}")


def _any_curve(obj, k):
    """The F-curve on the strength of map *k*, muted or not, or None."""
    path = f"ppf_angle_maps[{k}].strength"
    return next((c for c in get_id_fcurves(obj) if c.data_path == path), None)


def strength_curve(obj, k):
    """The F-curve that moves the strength of map *k*, or None. A muted one, by
    itself or by its group, moves nothing."""
    curve = _any_curve(obj, k)
    muted = curve is not None and (curve.mute or (curve.group is not None and curve.group.mute))
    return None if muted else curve


def has_keys(obj, k) -> bool:
    """Whether map *k* has strength keys, muted or not."""
    return _any_curve(obj, k) is not None


def describe(obj) -> list:
    """Each map of *obj* with its settings. One with keys has no single
    strength, so it is None there."""
    out = []
    for k, item in enumerate(obj.ppf_angle_maps):
        curve = strength_curve(obj, k)
        keys = [[float(p.co[0]), float(p.co[1])] for p in curve.keyframe_points] if curve is not None else []
        out.append({"name": item.name, **{f: getattr(item, f) for f in FIELDS}, "strength_keys": keys})
        if keys:
            out[-1]["strength"] = None
    return out


def mapped(group, obj) -> bool:
    """Whether *obj* of *group* has a rest angle map in use, or folds of an
    earlier solve that it starts with."""
    return group.object_type == "SHELL" and obj.type == "MESH" and (
        any(m.enabled for m in obj.ppf_angle_maps) or SOLVED_FOLDS in obj.data.attributes)


def _source_refusal(obj, name, source_type, source_name, mask) -> str:
    """Why map *name* cannot read what it names on *obj*, or ""."""
    if source_type == "VERTEX_GROUP" and source_name not in obj.vertex_groups:
        return iface_("Map '{map}' needs a vertex group of '{object}'; it has none called '{name}'").format(
            map=name, object=obj.name, name=source_name)
    if source_type == "EDGE_ATTRIBUTE":
        held = obj.data.attributes.get(source_name)
        if held is None or held.domain != "EDGE" or held.data_type != "FLOAT":
            return iface_("Map '{map}' needs a float attribute on the edges of '{object}'; it has none called '{name}'").format(
                map=name, object=obj.name, name=source_name)
    if mask and mask not in obj.vertex_groups:
        return iface_("The mask of map '{map}' is a vertex group '{object}' does not have: '{name}'").format(
            map=name, object=obj.name, name=mask)
    return ""


# --------------------------------------------------------------------------
# Sending
# --------------------------------------------------------------------------


def _weights(obj, name):
    from ..core.encoder.material_maps import _weights_from_vertex_group

    return np.array(_weights_from_vertex_group(obj, name))


def _edge_values(obj, name) -> tuple:
    """``(edges (N, 2), values (N,))`` of the edge attribute *name*. Reads what
    Edit Mode shows, where a mesh's own attributes are empty."""
    mesh = obj.data
    if obj.mode == "EDIT":
        bm = bmesh.from_edit_mesh(mesh)
        layer = bm.edges.layers.float[name]
        bm.verts.index_update()
        rows = np.array([(e.verts[0].index, e.verts[1].index, e[layer]) for e in bm.edges]).reshape(-1, 3)
        return rows[:, :2].astype(np.int64), rows[:, 2]
    values = np.empty(len(mesh.edges), dtype=np.float32)
    mesh.attributes[name].data.foreach_get("value", values)
    ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", ends)
    return ends.reshape(-1, 2), values


def _uv_refusal(obj, name) -> str:
    return iface_(
        "Map '{map}' has long wrinkles, whose direction is read from a UV map. "
        "Unwrap all of '{object}', or set Elongation to 1"
    ).format(map=name, object=obj.name)


def _uv_corners(obj) -> tuple:
    """``(vertices (T, 3), UVs (T, 3, 2))`` of the triangles of *obj* in its
    active UV map; none when it has no map."""
    mesh = obj.data
    if mesh.uv_layers.active is None:
        return np.empty((0, 3), dtype=np.int64), np.empty((0, 3, 2))
    if obj.mode == "EDIT":
        bm = bmesh.from_edit_mesh(mesh)
        layer = bm.loops.layers.uv.active
        loops = [loop for three in bm.calc_loop_triangles() for loop in three]
        return (np.array([loop.vert.index for loop in loops], dtype=np.int64).reshape(-1, 3),
                np.array([loop[layer].uv for loop in loops], dtype=np.float64).reshape(-1, 3, 2))
    loops, vertices = loop_triangle_loops(mesh), loop_triangle_indices(mesh)
    uv = np.empty(2 * len(mesh.loops), dtype=np.float32)
    mesh.uv_layers.active.uv.foreach_get("vector", uv)
    return vertices.astype(np.int32), uv.reshape(-1, 2)[loops]


def _angles(obj, item, points, own, tri, edges, faces):
    """The angles in degrees that map *item* adds at strength 1. *points* are in
    the world and *own* in the object's axes at world size."""
    refusal = _source_refusal(obj, item.name, item.source_type, item.source_name, item.mask)
    if refusal:
        raise ValueError(refusal)
    mask = _weights(obj, item.mask) if item.mask else None
    if item.source_type == "EDGE_ATTRIBUTE":
        found = angle_maps.attribute_angles(*_edge_values(obj, item.source_name), edges, len(points))
        if not np.isfinite(found).all():
            raise ValueError(iface_("Map '{map}' of '{object}' has an angle that is not a number").format(
                map=item.name, object=obj.name))
        if mask is not None:
            found = found * mask[edges].mean(axis=1)
    else:
        turned = angle_maps.opposed_winding_edges(tri)
        if turned:
            raise ValueError(iface_(
                "Map '{map}' cannot raise '{object}': its faces point to opposite sides across {count} edges. "
                "Select them all in Edit Mode and use Mesh > Normals > Recalculate Outside"
            ).format(map=item.name, object=obj.name, count=turned))
        if item.source_type == "RANDOM":
            refusal = _size_refusal(obj, item.name, item.size)
            if refusal:
                raise ValueError(refusal)
            if item.elongation > 1.0:
                height = angle_maps.directed_heights(
                    own, *_uv_corners(obj), item.height, item.size, item.seed, item.elongation, item.direction)
                if height is None:
                    raise ValueError(_uv_refusal(obj, item.name))
            else:
                height = angle_maps.random_heights(own, item.height, item.size, item.seed)
        else:
            height = item.height * _weights(obj, item.source_name)
        found = angle_maps.raised_angles(points, tri, edges, faces, height if mask is None else height * mask)
    if item.keep_folds:
        folds, _ = fold_ops.read_folds(obj)
        if len(folds):
            found = np.where(angle_maps.attribute_angles(folds, np.ones(len(folds)), edges, len(points)) > 0.0, 0.0, found)
    return found


def _refuse_other_animation(obj):
    """Raise ValueError for a map in use that is moved by what the encoder does
    not read."""
    from ..core.utils import slot_fcurve_bags

    data = obj.animation_data
    if data is None:
        return
    used = {k for k, item in enumerate(obj.ppf_angle_maps) if item.enabled}

    def moves(curve):
        at = _PATH.match(curve.data_path)
        return at is not None and int(at[1]) in used
    moved = any(moves(d) for d in data.drivers) or any(
        moves(c)
        for track in data.nla_tracks for strip in track.strips
        for curves in slot_fcurve_bags(strip.action, strip.action_slot) for c in curves)
    if moved:
        raise ValueError(iface_(
            "A rest angle map of '{object}' is moved by a driver or an NLA strip, which is not read. "
            "Key its Strength instead").format(object=obj.name))


def _refuse_past_limit(obj, value) -> None:
    most = np.abs(value).max(initial=0.0)
    if most > angle_maps.LIMIT:
        raise ValueError(iface_(
            "The rest angle maps of '{object}' add up to {angle} degrees at an edge; 180 is the most. "
            "Lower a Height or a Strength").format(object=obj.name, angle=f"{most:.0f}"))


def payload(group, obj, vert, tri, matrix, state) -> dict:
    """The rest angle maps of *obj* as the scene carries them: one sum of all
    maps in use, and of the folds kept from an earlier solve, over the shipped
    triangles *tri* of *vert*, at as few times as say how the strengths move. Empty when nothing bends. Raises ValueError."""
    from ..core.encoder import frame_to_time, resolve_solver_fps, resolve_start_frame

    seam_ops._sync_edit(obj)
    _refuse_other_animation(obj)
    rows = [(k, item) for k, item in enumerate(obj.ppf_angle_maps) if item.enabled]
    vert = np.asarray(vert, dtype=np.float64)
    tri = np.asarray(tri, dtype=np.int64).reshape(-1, 3)
    linear = np.array(matrix, dtype=np.float64).reshape(4, 4)[:3, :3]
    points = vert @ linear.T
    # The wrinkles belong to the cloth: moving or turning it keeps them.
    own = vert * np.linalg.norm(linear, axis=0)
    edges, faces = angle_maps.interior_edges(tri)
    layers = [_angles(obj, item, points, own, tri, edges, faces) for _, item in rows]

    start, count = resolve_start_frame(state), max(1, int(state.frame_count))
    frames = range(start, start + count)
    strengths = np.empty((count, len(rows)))
    for column, (k, item) in enumerate(rows):
        curve = strength_curve(obj, k)
        strengths[:, column] = item.strength if curve is None else [max(0.0, curve.evaluate(f)) for f in frames]
    fps = resolve_solver_fps(state)
    times = [frame_to_time(f, fps, start) for f in frames]
    edge, time, value = angle_maps.combined(edges, layers, times, strengths)
    _refuse_past_limit(obj, value)
    if len(time) > 1 and (group.enable_bend_plasticity or keeps_folds(group)):
        raise ValueError(iface_(
            "'{object}' has a rest angle map with a keyed Strength and group '{group}' enables Bend "
            "Plasticity or Keeps Folds; both change the rest angles. Turn that off, or remove the keys"
        ).format(object=obj.name, group=group.name))
    folds = solved_folds(obj.data, edges)[:, 0]
    if folds.any():
        edge, time, value = angle_maps.combined(
            edges, [*layers, folds], times, np.column_stack([strengths, np.ones(count)]))
        if len(time) == 1:
            # Past half a turn an angle goes on from the other side.
            value = (value + 180.0) % 360.0 - 180.0
        _refuse_past_limit(obj, value)
    if not len(edge):
        return {}
    if value.size > _MOST_VALUES:
        raise ValueError(iface_(
            "The rest angle maps of '{object}' change at {times} frames, which is too much for {edges} edges. "
            "Use straight keys").format(object=obj.name, times=len(time), edges=len(edge)))
    return {"angle_edge": edge, "angle_time": time, "angle_value": value}


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


def _write_refusal(scene, obj) -> str:
    """Why the maps of *obj* cannot be written, or "". They are on the object,
    so a mesh linked from another file does not matter."""
    if obj is None or obj.type != "MESH":
        return iface_("Rest angle maps need a mesh")
    if obj.library is not None or obj.override_library is not None:
        return iface_("'{object}' is linked from another file, which cannot be changed here").format(object=obj.name)
    if obj.mode == "EDIT":
        # An undo step of Edit Mode holds the mesh and not the maps.
        return iface_("Leave Edit Mode of '{object}' to change its rest angle maps").format(object=obj.name)
    return seam_ops.write_refusal(scene)


def _keys_refusal(obj) -> str:
    """Why keys of *obj* cannot be written or removed, or "": its action is
    linked, or moves another object too, whose maps would lose their keys."""
    reason = linked_object_action_refusal([obj])
    data = obj.animation_data
    if reason or data is None or data.action is None or data.action_slot is None:
        return reason
    mine = data.action, data.action_slot.handle
    others = [o.name for o in bpy.data.objects
              if o != obj and (d := o.animation_data) is not None and d.action is not None
              and d.action_slot is not None and (d.action, d.action_slot.handle) == mine]
    if not others:
        return ""
    return iface_(
        "The keys of '{object}' are shared with {others}, whose rest angle maps would change too. Give it "
        "its own first (Object > Relations > Make Single User > Object Animation)"
    ).format(object=obj.name, others=", ".join(f"'{n}'" for n in others[:3]))


def _curves(obj, first, last=None) -> list:
    """``(row, field, F-curve)`` of the maps *first* to *last* (the end) of *obj*."""
    found = [(int(at[1]), at[2], c) for c in get_id_fcurves(obj) if (at := _PATH.match(c.data_path))]
    return [r for r in found if r[0] >= first and (last is None or r[0] <= last)]


def _require(scene, obj, keys=False):
    """Raise ValueError when the maps of *obj*, and with *keys* its keys,
    cannot be written."""
    reason = _write_refusal(scene, obj) or (_keys_refusal(obj) if keys else "")
    if reason:
        raise ValueError(reason)


def _mean_edge(obj) -> float:
    """The mean edge of the mesh of *obj* at world size."""
    mesh = obj.data
    if not len(mesh.edges):
        return 0.0
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", ends)
    world = co.reshape(-1, 3) @ np.array(obj.matrix_world)[:3, :3].T
    return float(np.linalg.norm(world[ends[0::2]] - world[ends[1::2]], axis=1).mean())


def _size_refusal(obj, name, size) -> str:
    """Why random wrinkles of *size* cannot be shown by the mesh of *obj*, or ""."""
    least = _LEAST_EDGES * _mean_edge(obj)
    if size >= least:
        return ""
    return iface_(
        "Map '{map}' has wrinkles of size {size}, too fine for the mesh of '{object}'. "
        "Use a Size of {least} or more, or a finer mesh"
    ).format(map=name, size=f"{size:.3g}", object=obj.name, least=f"{math.ceil(least * 1000.0) / 1000.0:.6g}")


def _fitted(obj, given) -> dict:
    """*given* with the size and height random wrinkles get when left out: a
    size the mesh can show, no finer than the default, and the default's slope."""
    rna = map_models.RestAngleMapItem.bl_rna.properties
    if given.get("source_type", rna["source_type"].default) != "RANDOM":
        return given
    height, size = rna["height"].default, rna["size"].default
    given = dict(given)
    if "size" not in given:
        fit = float(f"{_FITTED_EDGES * _mean_edge(obj):.2g}")
        given["size"] = min(rna["size"].hard_max, max(size, fit))
    if "height" not in given:
        given["height"] = min(rna["height"].hard_max, height * float(given["size"]) / size)
    return given


def _checked(obj, name, values, new=FIELDS) -> dict:
    """*values* within the limits of the settings, naming what *obj* has.
    Only the *new* ones are judged against the mesh."""
    rna = map_models.RestAngleMapItem.bl_rna.properties
    out = {}
    for field, value in values.items():
        prop = rna[field]
        if prop.type == "ENUM":
            if value not in prop.enum_items:
                raise ValueError(f"A {field} is one of {', '.join(prop.enum_items.keys())}")
        elif prop.type in ("FLOAT", "INT"):
            value = float(value) if prop.type == "FLOAT" else int(value)
            if not (math.isfinite(value) and prop.hard_min <= value <= prop.hard_max):
                raise ValueError(f"The {field} is a number from {prop.hard_min:g} to {prop.hard_max:g}")
        out[field] = value
    refusal = _source_refusal(obj, name, out["source_type"], out["source_name"], out["mask"])
    if not refusal and out["source_type"] == "RANDOM":
        if "size" in new or "source_type" in new:
            refusal = _size_refusal(obj, name, out["size"])
        if (not refusal and ("elongation" in new or "source_type" in new)
                and out["elongation"] > 1.0 and obj.data.uv_layers.active is None):
            refusal = _uv_refusal(obj, name)
    if refusal:
        raise ValueError(refusal)
    return out


def _checked_keys(keys) -> list:
    try:
        rows = sorted((float(f), float(v)) for f, v in keys or ())
    except (TypeError, ValueError):
        raise ValueError("strength_keys is a list of [frame, strength]") from None
    high = map_models.RestAngleMapItem.bl_rna.properties["strength"].hard_max
    if any(not (math.isfinite(f) and 0.0 <= v <= high) for f, v in rows):
        raise ValueError(f"A strength key is a frame and a strength from 0 to {high:g}")
    if any(abs(f) > MAX_TIMELINE_FRAME for f, _ in rows):
        raise ValueError(f"A strength key's frame is from -{MAX_TIMELINE_FRAME} to {MAX_TIMELINE_FRAME}, as far as Blender's timeline goes")
    if len({f for f, _ in rows}) < len(rows):
        raise ValueError("Two strength keys are on one frame")
    return rows


def _drop_keys(obj, k):
    remove_id_curves(obj, f"ppf_angle_maps[{k}].")


def _key(obj, k, keys):
    """Key the strength of map *k* at *keys*, straight between them."""
    item = obj.ppf_angle_maps[k]
    for frame, value in keys:
        item.strength = value
        item.keyframe_insert("strength", frame=frame)
    set_linear_keys(strength_curve(obj, k))


def _plan(scene, obj, name, strength_keys, given) -> tuple:
    """``(name, row, settings, keys)`` of a map asked for. Raises ValueError."""
    _require(scene, obj)
    rna = map_models.RestAngleMapItem.bl_rna.properties
    plain = {f: rna[f].default for f in FIELDS}
    unknown = set(given) - set(plain)
    if unknown:
        raise ValueError(f"A rest angle map has no {', '.join(sorted(unknown))}")
    name = name.strip()
    names = [item.name for item in obj.ppf_angle_maps]
    if not name:
        name = next(n for n in (f"Map {i}" for i in range(1, len(names) + 2)) if n not in names)
    values, keys = _checked(obj, name, {**plain, **_fitted(obj, given)}), _checked_keys(strength_keys)
    k = names.index(name) if name in names else len(names)
    _require(scene, obj, keys=bool(keys or _curves(obj, k, k)))
    return name, k, values, keys


def check_map(scene, obj, *, name="", strength_keys=None, **given):
    """Raise the ValueError ``add_map`` would, writing nothing."""
    _plan(scene, obj, name, strength_keys, given)


def add_map(scene, obj, *, name="", strength_keys=None, **given) -> int:
    """A map on *obj* with the *given* settings, the others at their defaults,
    but a size and a height that fit the mesh. A map of that *name* is
    replaced, keys too. Returns its row."""
    name, k, values, keys = _plan(scene, obj, name, strength_keys, given)
    if k == len(obj.ppf_angle_maps):
        obj.ppf_angle_maps.add().name = name
    _drop_keys(obj, k)
    for field, value in values.items():
        setattr(obj.ppf_angle_maps[k], field, value)
    if keys:
        _key(obj, k, keys)
    obj.ppf_angle_maps_index = k
    return k


def set_map(scene, obj, name, **changes) -> int:
    """``set_row`` of the map called *name*. Returns its row."""
    _require(scene, obj)
    k = find_map(obj, name)
    set_row(scene, obj, k, **changes)
    return k


def set_row(scene, obj, k, *, new_name="", strength_keys=None, **given):
    """Change the *given* settings of map *k*. A strength or keys given take
    the place of the keys it has. Without either the highest key stays as its
    strength, not what the present frame happens to show."""
    _require(scene, obj)
    item = obj.ppf_angle_maps[k]
    values = _checked(obj, item.name, {**{f: getattr(item, f) for f in FIELDS}, **given}, given)
    keys = _checked_keys(strength_keys)
    if new_name and new_name != item.name and any(other.name == new_name for other in obj.ppf_angle_maps):
        raise ValueError(f"'{obj.name}' already has a rest angle map '{new_name}'")
    rekeyed = "strength" in given or strength_keys is not None
    curve = _any_curve(obj, k)
    _require(scene, obj, keys=bool(keys or (rekeyed and _curves(obj, k, k))))
    if new_name:
        item.name = new_name
    if rekeyed:
        peak = max((p.co[1] for p in curve.keyframe_points), default=item.strength) if curve is not None else None
        _drop_keys(obj, k)
        if peak is not None:
            item.strength = peak
    for field in given:
        setattr(item, field, values[field])
    if keys:
        _key(obj, k, keys)


def key_map(scene, obj, name, frame, strength) -> int:
    """Key the strength of map *name* at *frame*. Returns how many keys it has."""
    _require(scene, obj, keys=True)
    k = find_map(obj, name)
    keys = _checked_keys([[frame, strength]])
    if has_keys(obj, k) and strength_curve(obj, k) is None:
        raise ValueError(iface_(
            "The strength keys of map '{map}' are muted, so a new one would do nothing. Unmute them, or remove them"
        ).format(map=name))
    _key(obj, k, keys)
    return len(strength_curve(obj, k).keyframe_points)


def check_removal(scene, obj):
    """Raise ValueError when a map of *obj* could not be removed."""
    _require(scene, obj, keys=bool(_curves(obj, 0)))


def remove_map(scene, obj, name):
    """``remove_row`` of the map called *name*."""
    _require(scene, obj)
    remove_row(scene, obj, find_map(obj, name))


def remove_row(scene, obj, k):
    """Drop map *k* with its keys and driver. Those of the maps after it follow
    their maps to the row before."""
    _require(scene, obj, keys=bool(_curves(obj, k)))
    _drop_keys(obj, k)
    later = _curves(obj, k + 1)
    if obj.animation_data is not None:
        later += [(int(at[1]), at[2], d) for d in obj.animation_data.drivers
                  if (at := _PATH.match(d.data_path)) and int(at[1]) > k]
    obj.ppf_angle_maps.remove(k)
    for row, field, curve in sorted(later, key=lambda r: r[:2]):
        curve.data_path = f"ppf_angle_maps[{row - 1}].{field}"
    obj.ppf_angle_maps_index = max(0, min(obj.ppf_angle_maps_index, len(obj.ppf_angle_maps) - 1))


def ease_in(scene, obj, k) -> tuple:
    """Key map *k* from 0 at the starting frame to its strength one second on,
    so that the cloth does not swing at the start. Returns both frames."""
    from ..core.encoder import resolve_fps, resolve_start_frame
    from ..models.groups import get_addon_data

    item = obj.ppf_angle_maps[k]
    if has_keys(obj, k):
        raise ValueError(iface_("'{map}' has strength keys already. Remove them first").format(map=item.name))
    if not item.strength > 0.0:
        raise ValueError(iface_("The Strength of '{map}' is 0, so there is nothing to ease in. Raise it first").format(
            map=item.name))
    state = get_addon_data(scene).state
    start = resolve_start_frame(state)
    end = start + max(1, round(resolve_fps(state)))
    set_row(scene, obj, k, strength_keys=[[start, 0.0], [end, item.strength]])
    return start, end


# --------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------


class _MapOperator(Operator):
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return seam_ops._poll(cls) and stitch_line_ops.piece(context) is not None

    def piece(self, context):
        """The cloth, in Object Mode from here on: an undo step of Edit Mode
        would not hold its maps."""
        obj = stitch_line_ops.piece(context)
        if obj.mode == "EDIT":
            selection.set_mode("OBJECT")
        return obj


# [node] rest_angle_map
# [feature] op:object.angle_map_add
@refuse_when_unavailable
class OBJECT_OT_AngleMapAdd(_MapOperator):
    """Add a map of rest angles to this cloth, so that it starts wrinkled"""

    bl_idname = "object.angle_map_add"
    bl_label = "Add Rest Angle Map"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_AngleMapAdd.source_type
    source_type: EnumProperty(name="Source", items=map_models.SOURCES, options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        obj = self.piece(context)
        given = {"source_type": self.source_type}
        if self.source_type == "VERTEX_GROUP":
            active = obj.vertex_groups.active
            if active is None:
                return seam_ops._fail(self, iface_("Paint a vertex group first: its weight is the height"))
            given["source_name"] = active.name
        elif self.source_type == "RANDOM":
            given["seed"] = random.randrange(100000)
        try:
            add_map(context.scene, obj, **given)
        except ValueError as exc:
            return seam_ops._fail(self, exc)
        return {"FINISHED"}


class _MapRowOperator(_MapOperator):
    # [feature] prop:_MapRowOperator.index
    index: IntProperty(options={"HIDDEN"})  # pyright: ignore

    def run(self, context, act):
        """Do ``act(scene, obj, row)``."""
        obj = self.piece(context)
        if not 0 <= self.index < len(obj.ppf_angle_maps):
            return {"CANCELLED"}
        try:
            act(context.scene, obj, self.index)
        except ValueError as exc:
            return seam_ops._fail(self, exc)
        return {"FINISHED"}


# [node] action.remove_rest_angle_map
# [feature] op:object.angle_map_remove
@refuse_when_unavailable
class OBJECT_OT_AngleMapRemove(_MapRowOperator):
    """Remove this map and its keys"""

    bl_idname = "object.angle_map_remove"
    bl_label = "Remove Rest Angle Map"

    def execute(self, context):
        return self.run(context, remove_row)


# [node] rest_angle_map.seed
# [feature] op:object.angle_map_new_seed
@refuse_when_unavailable
class OBJECT_OT_AngleMapNewSeed(_MapRowOperator):
    """Take other random wrinkles of the same height and size"""

    bl_idname = "object.angle_map_new_seed"
    bl_label = "New Seed"

    def execute(self, context):
        return self.run(context, lambda scene, obj, k: set_row(scene, obj, k, seed=random.randrange(100000)))


# [node] rest_angle_map.strength
# [feature] op:object.angle_map_ease_in
@refuse_when_unavailable
class OBJECT_OT_AngleMapEaseIn(_MapRowOperator):
    """Key the strength from 0 to its value over the first second, so the cloth does not swing at the start"""

    bl_idname = "object.angle_map_ease_in"
    bl_label = "Ease In Wrinkles"

    def execute(self, context):
        def act(scene, obj, k):
            start, end = ease_in(scene, obj, k)
            # [feature] msg:OBJECT_OT_AngleMapEaseIn.comes_in_from_frame_to
            self.report({"INFO"}, iface_("{map} comes in from frame {start} to {end}").format(
                map=obj.ppf_angle_maps[k].name, start=start, end=end))
        return self.run(context, act)


_CLASSES = (OBJECT_OT_AngleMapAdd, OBJECT_OT_AngleMapRemove, OBJECT_OT_AngleMapNewSeed, OBJECT_OT_AngleMapEaseIn)


def register():
    map_models.register()
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    map_models.unregister()
