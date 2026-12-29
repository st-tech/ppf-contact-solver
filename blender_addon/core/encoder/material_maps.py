# File: encoder/material_maps.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Credit: Painted and animated material parameters were requested by
# VerMaxArts, Geetaur, ilisho, polyworks-art and recappingdude-code (GitHub
# issues #47, #48, #54, #120, #142).
#
# Reads a group's spatial material maps into per-vertex weight arrays.
#
# A map varies one parameter across the surface, or along a rod: the effective
# value at a vertex is lerp(base, target, weight), with `base` the group's own
# slider (or that frame's animated value, so a parameter can be animated and
# mapped at once). Weight 0 reproduces the unmapped result exactly, which is
# what keeps the calibrated presets meaningful.

import math

import numpy as np

from ...models.material_maps import (
    MAP_OBJECT_TYPES,
    SOLVER_KEY,
    base_property,
    gate_reason,
    to_solver_value,
)
from ...i18n.text import iface_
from .steps import drain


def _weights_from_vertex_group(obj, name):
    """Per-vertex weights from a vertex group, 0 where a vertex is not in it.

    `vg.weight(i)` raises for a vertex the group does not contain, which is the
    normal case for a painted region rather than an error, so absence reads as
    zero: unpainted geometry keeps the group's own value.
    """
    vg = obj.vertex_groups.get(name)
    if vg is None:
        raise ValueError(
            iface_(
                "object '{object}' has no vertex group '{name}' for its material "
                "map"
            ).format(object=obj.name, name=name)
        )
    # One walk over the vertices, reading each vertex's own group list: asking
    # the group for every vertex raised once per unpainted one.
    index = vg.index
    out = [0.0] * len(obj.data.vertices)
    for i, vert in enumerate(obj.data.vertices):
        for g in vert.groups:
            if g.group == index:
                out[i] = float(g.weight)
                break
    return out


def _weights_from_attribute(obj, name, context):
    """Per-vertex weights from a float attribute on the POINT domain.

    The attribute is read off the EVALUATED object, which is where a Store
    Named Attribute node in a Geometry Nodes modifier writes it. The evaluated
    vertex count must equal the base mesh's, because the weights are shipped
    against the base mesh's vertex order.
    """
    eval_obj = obj.evaluated_get(context.evaluated_depsgraph_get())
    if eval_obj == obj:
        # Not a Geometry Nodes problem: the object is not in the depsgraph at
        # all, so no modifier ran and no attribute a modifier writes exists.
        raise ValueError(
            iface_(
                "object '{object}' is excluded from evaluation, so its modifier "
                "stack did not run and attribute '{name}' cannot be read from it. "
                "Disable in Viewports (the monitor icon) and excluding the "
                "collection from the view layer both do this; Hide in Viewport "
                "(the eye icon) does not."
            ).format(object=obj.name, name=name)
        )
    kinds = {m.type for m in obj.modifiers}
    if "WIREFRAME" in kinds and "NODES" not in kinds:
        # A mesh rod is drawn through the Wireframe modifier its group gives it,
        # which replaces the vertices. Only Geometry Nodes can write an
        # attribute, so without it the base mesh holds the same weights.
        eval_obj = obj
    eval_mesh = eval_obj.to_mesh()
    try:
        attr = eval_mesh.attributes.get(name)
        if attr is None:
            raise ValueError(
                iface_(
                    "object '{object}' has no attribute '{name}' for its material "
                    "map. A vertex group is read by name from the object; an "
                    "attribute is read from the evaluated mesh, so a Geometry "
                    "Nodes output has to reach the modifier stack's result."
                ).format(object=obj.name, name=name)
            )
        if attr.domain != "POINT":
            raise ValueError(
                iface_(
                    "attribute '{name}' on '{object}' is on the {domain} domain; a "
                    "material map needs per-vertex (POINT) weights"
                ).format(
                    name=name,
                    object=obj.name,
                    domain=attr.domain,
                )
            )
        if attr.data_type not in ("FLOAT", "INT"):
            raise ValueError(
                iface_(
                    "attribute '{name}' on '{object}' has type {data_type}; a "
                    "material map needs a scalar float"
                ).format(
                    name=name,
                    object=obj.name,
                    data_type=attr.data_type,
                )
            )
        n_base = len(obj.data.vertices)
        if len(eval_mesh.vertices) != n_base:
            raise ValueError(
                iface_(
                    "object '{object}' evaluates to {evaluated_count} vertices but "
                    "its base mesh has {n_base}, so the weights in attribute "
                    "'{name}' cannot be matched to the vertices the solver "
                    "receives. Read the map from a vertex group, or move the "
                    "modifier that changes the vertex count."
                ).format(
                    object=obj.name,
                    evaluated_count=len(eval_mesh.vertices),
                    n_base=n_base,
                    name=name,
                )
            )
        return [float(d.value) for d in attr.data]
    finally:
        eval_obj.to_mesh_clear()


def _clamped_weights(w, object_name, source_name):
    """`w` clamped into [0, 1], refusing a weight that is not a finite number.

    The solver blends in [0, 1]. A painted weight is already in range, but an
    attribute holds whatever wrote it, and a value outside the interval would
    push the parameter past its target rather than toward it. A non-finite
    weight is refused rather than clamped: `min(1.0, max(0.0, nan))` is `0.0`,
    which reads as "use the base value" and hides the source of the NaN.
    """
    values = np.asarray(w, dtype=np.float64)
    bad = np.flatnonzero(~np.isfinite(values))
    if bad.size:
        i = int(bad[0])
        raise ValueError(
            iface_(
                "weight {weight} at vertex {vertex} of '{object_name}' comes "
                "from '{source_name}' and is not a finite number, so it names "
                "no point between the group's value and the map target"
            ).format(
                weight=float(values[i]),
                vertex=i,
                object_name=object_name,
                source_name=source_name,
            )
        )
    # ``+ 0.0`` turns a negative zero into zero, as ``max(0.0, x)`` did.
    return (np.clip(values, 0.0, 1.0) + 0.0).tolist()


def _witness_tracks(frames, per_object):
    """One weight sequence per authored TIME, chosen by curvature at that time.

    The decimation keeps a sample only when some series deviates from the
    straight line through its two neighbors, so the question it asks is about
    CURVATURE, not about magnitude of change. A vertex that moves a long way
    but affinely needs no interior sample at all, while one that moves a short
    way with a kink needs exactly the authored time where it bends. Selecting
    by largest change answers the wrong question and lets an authored
    excursion be interpolated away.

    The chosen vertex's own sequence is used rather than a synthetic ramp, so
    the decimation's relative tolerance is anchored to a value the solver will
    actually carry.
    """
    tracks = []
    # One array per object: row k is the weights at the k-th authored time.
    series = {
        uuid: np.asarray(weights, dtype=np.float64)
        for uuid, weights in per_object.items()
        if all(len(row) for row in weights)
    }
    for k in range(1, len(frames)):
        best_dev, best_track = 0.0, None
        for weights in series.values():
            here = weights[k]
            before = weights[k - 1]
            if k + 1 < len(frames):
                after = weights[k + 1]
                span = frames[k + 1] - frames[k - 1]
                alpha = (frames[k] - frames[k - 1]) / span if span else 0.0
                dev = np.abs(here - (before + (after - before) * alpha))
            else:
                # The track holds after the last authored frame, so the
                # kink there is the last segment's own change.
                dev = np.abs(here - before)
            vertex = int(np.argmax(dev))
            if dev[vertex] > best_dev:
                best_dev = float(dev[vertex])
                best_track = weights[:, vertex].tolist()
        # A time where no vertex bends needs no sample of its own: the base's
        # own series already governs the composed value there.
        if best_track is not None and best_dev > 0.0:
            tracks.append(best_track)
    return tracks


def _sample_sources(group, entry, start_frame):
    """`[(frame, source_type, source_name)]` for one map, earliest first.

    The row's own source is the map at the start frame; each sample names a
    different source reached at its own frame.
    """
    sources = [(int(start_frame), entry.source_type, entry.source_name)]
    seen = {int(start_frame)}
    for sample in sorted(entry.samples, key=lambda s: int(s.frame)):
        frame = int(sample.frame)
        if frame <= int(start_frame):
            raise ValueError(
                iface_(
                    "group '{group}' has a '{parameter}' map sample at frame "
                    "{frame}, at or before the start frame {start_frame}. The "
                    "map's own source is already the weights at the start frame."
                ).format(
                    group=group.name,
                    parameter=entry.parameter,
                    frame=frame,
                    start_frame=int(start_frame),
                )
            )
        if frame in seen:
            raise ValueError(
                iface_(
                    "group '{group}' has two '{parameter}' map samples at frame "
                    "{frame}"
                ).format(
                    group=group.name,
                    parameter=entry.parameter,
                    frame=frame,
                )
            )
        if not sample.source_name:
            raise ValueError(
                iface_(
                    "group '{group}' has a '{parameter}' map sample at frame "
                    "{frame} with no source name"
                ).format(
                    group=group.name,
                    parameter=entry.parameter,
                    frame=frame,
                )
            )
        seen.add(frame)
        sources.append((frame, sample.source_type, sample.source_name))
    return sources


def _weights_from_hair(obj, source_type, name, context):
    """Per-point weights of a Hair Curves object, whose points are its rod
    vertices.

    Hair Curves have no vertex groups, so a map on one reads a point
    attribute. It is read where the shipped pose is read
    (`hair_curves.eval_point_weights`): the groom's own attribute, or one a
    Geometry Nodes modifier in front of the solver's cache stores.
    """
    if source_type == "VERTEX_GROUP":
        raise ValueError(
            iface_(
                "Hair Curves '{object}' has no vertex groups, so its material map "
                "cannot read vertex group '{name}'. Set the map's Source to "
                "Attribute and name a float point attribute."
            ).format(object=obj.name, name=name)
        )
    from ..hair_curves import eval_point_weights

    return eval_point_weights(obj, name, context).tolist()


def _read_weights(obj, source_type, source_name, context):
    """One weight per vertex of `obj`, clamped into [0, 1]."""
    if obj.type == "CURVES":
        w = _weights_from_hair(obj, source_type, source_name, context)
    elif source_type == "VERTEX_GROUP":
        w = _weights_from_vertex_group(obj, source_name)
    else:
        w = _weights_from_attribute(obj, source_name, context)
    return _clamped_weights(w, obj.name, source_name)


def _refuse_unmappable_object(group, key, assigned, obj):
    """Raise unless `obj` is an object a map on `group` can read weights from."""
    if obj is not None and obj.type in MAP_OBJECT_TYPES.get(group.object_type, ()):
        return
    if obj is not None and obj.type == "CURVE":
        raise ValueError(
            iface_(
                "group '{group}' has a '{key}' map but its object '{object}' is a "
                "Curve, whose rod vertices are sampled along the curve and are not "
                "points a weight can be authored on. Convert it to a mesh or to "
                "Hair Curves, or remove it from the group."
            ).format(group=group.name, key=key, object=assigned.name)
        )
    raise ValueError(
        iface_(
            "group '{group}' has a '{key}' map but its object '{object}' is "
            "missing or is not an object a map can read weights from. Re-pick the "
            "object, or remove it from the group."
        ).format(group=group.name, key=key, object=assigned.name)
    )


def _property_floor(group, key, prop_name) -> float:
    """The hard minimum of the property a map drives, or a refusal."""
    try:
        return float(group.bl_rna.properties[prop_name].hard_min)
    except (KeyError, AttributeError, TypeError) as e:
        raise ValueError(
            iface_(
                "group '{group}' has a '{key}' map, but its property '{prop_name}' "
                "has no readable minimum: {error}"
            ).format(
                group=group.name,
                key=key,
                prop_name=prop_name,
                error=e,
            )
        ) from e


def encode_material_maps(context, groups, fps, start_frame):
    """:func:`encode_material_map_steps` run to its end."""
    return drain(encode_material_map_steps(context, groups, fps, start_frame))


def encode_material_map_steps(context, groups, fps, start_frame):
    """Per-group spatial maps and the series their decimation needs, as steps:
    it yields after each source it reads, and returns ``(payload, schedules)``.

    The payload is ``{group_uuid: {solver_key: row}}``. A static map's row is
    ``{"target": float, "weights": {object_uuid: [w per vertex]}}``. A map with
    samples ships ``{"target": float, "times": [seconds],
    "weight_frames": {object_uuid: [[w per vertex] per time]}}`` instead. A row
    carries one of the two, never both.

    The schedules are not shipped. They carry, per authored segment, the
    composed value of the vertex whose weight moves most on that segment, so
    the shared keyframe axis keeps the times a moving map needs.
    """
    from . import frame_to_time
    from ..uuid_registry import get_object_by_uuid

    out = {}
    schedules = {}
    reads = {}
    for group in groups:
        maps = [m for m in getattr(group, "material_maps", []) if m.enabled]
        if not maps:
            continue
        obj_type = group.object_type
        per_key = {}
        for entry in maps:
            key = entry.parameter
            if base_property(key, obj_type) is None:
                raise ValueError(
                    iface_(
                        "group '{group}' maps '{key}', which is not available as a "
                        "map on a {obj_type} group. A map is reduced to one "
                        "coefficient per element, so the parameter has to be one "
                        "this group's elements read."
                    ).format(
                        group=group.name,
                        key=key,
                        obj_type=obj_type,
                    )
                )
            if not entry.source_name:
                raise ValueError(
                    iface_(
                        "group '{group}' has a '{key}' map with no source name"
                    ).format(group=group.name, key=key)
                )
            if key in per_key:
                # Two maps on one parameter have no defined composition: the
                # blend is base-to-target, and a second target is a different
                # answer for the same value, not a refinement of it.
                raise ValueError(
                    iface_(
                        "group '{group}' has two maps driving '{key}'; each "
                        "parameter takes at most one"
                    ).format(group=group.name, key=key)
                )
            # Validate the target against the mapped property's OWN floor, not
            # against zero: `young-mod` has a positive minimum, so a target of
            # 0.0 clears a non-negative test and then aborts the build.
            prop_name = base_property(key, obj_type)
            floor = _property_floor(group, key, prop_name)
            if not math.isfinite(entry.target_value):
                raise ValueError(
                    iface_(
                        "group '{group}' has a '{key}' map whose target is "
                        "{target}, which is not a finite number"
                    ).format(
                        group=group.name,
                        key=key,
                        target=entry.target_value,
                    )
                )
            if entry.target_value < floor:
                extra = (
                    iface_(
                        " A negative target does not tighten the parameter: it "
                        "switches the term off on exactly the painted elements."
                    )
                    if floor == 0.0 else ""
                )
                raise ValueError(
                    iface_(
                        "group '{group}' has a '{key}' map with a target of "
                        "{target}, below the {floor} minimum the '{prop_name}' "
                        "slider itself enforces.{extra}"
                    ).format(
                        group=group.name,
                        key=key,
                        target=entry.target_value,
                        floor=floor,
                        prop_name=prop_name,
                        extra=extra,
                    )
                )
            target = to_solver_value(group, key, entry.target_value)
            if target is None:
                raise ValueError(
                    iface_(
                        "group '{group}' has a '{key}' map, but {reason}, so the "
                        "group does not use the parameter. A map target "
                        "cannot reintroduce a value the group switched off; turn "
                        "the parameter on, or remove the map."
                    ).format(
                        group=group.name,
                        key=key,
                        reason=gate_reason(group, key),
                    )
                )
            sources = _sample_sources(group, entry, start_frame)
            if len(sources) > 1 and obj_type != "SHELL":
                raise ValueError(
                    iface_(
                        "group '{group}' has a '{key}' map keyed over time, which "
                        "a {obj_type} group does not carry: the solver has no "
                        "per-element material schedule for it."
                    ).format(
                        group=group.name,
                        key=key,
                        obj_type=obj_type,
                    )
                )
            per_object = {}
            for assigned in group.assigned_objects:
                if not assigned.included:
                    continue
                # The weights ship keyed by uuid, so they are resolved by uuid
                # too. A name lookup would lose the map of a renamed object
                # while still shipping its uuid as the key.
                obj = get_object_by_uuid(assigned.uuid)
                _refuse_unmappable_object(group, key, assigned, obj)
                rows = []
                for _frame, source_type, source_name in sources:
                    # Maps of one group (and of several) often paint the same
                    # source: it is read once per object, then shared. The
                    # frame does not change inside this call, so a source read
                    # now is the same at every later read.
                    read_key = (obj.as_pointer(), source_type, source_name)
                    if read_key not in reads:
                        reads[read_key] = _read_weights(
                            obj, source_type, source_name, context
                        )
                        yield
                    rows.append(reads[read_key])
                per_object[assigned.uuid] = rows
            if not per_object:
                continue
            if len(sources) == 1:
                per_key[key] = {
                    "target": target,
                    "weights": {u: w[0] for u, w in per_object.items()},
                }
            else:
                frames = [f for f, _t, _n in sources]
                per_key[key] = {
                    "target": target,
                    "times": [
                        max(0.0, frame_to_time(f, fps, start_frame)) for f in frames
                    ],
                    "weight_frames": per_object,
                }
                schedules.setdefault(group.uuid, {})[key] = {
                    "target": target,
                    "frames": frames,
                    "tracks": _witness_tracks(frames, per_object),
                }
        if per_key:
            out[group.uuid] = {SOLVER_KEY.get(key, key): row for key, row in per_key.items()}
    return out, schedules
