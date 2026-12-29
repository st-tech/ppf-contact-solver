# File: encoder/param_anim.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Sampling of Blender F-curves on a group's material sliders into the
# per-object material schedules the solver reads.
#
# The artist keyframes the slider itself; there is no separate keyframe list to
# fill in. That is the whole point of the feature: a property that offers a
# keyframe button has to honor the curve drawn on it, and the ones that cannot
# carry `options=NOT_ANIMATABLE` so Blender never offers the button.

import bpy  # pyright: ignore
import numpy as np

from ...models.material_maps import SOLVER_KEY, gate_open, to_solver_value
from ..utils import get_id_fcurves
from ...i18n.text import iface_


# Solver key -> how to read it off a group, per object type.
#
# `prop` is the addon property holding the value, chosen by object type where
# the UI splits it. Every sample then goes through `to_solver_value`, which is
# the same conversion the static value takes, so a curve on a percent slider
# ships a fraction and a curve on a pascal slider ships Pa/rho. A key whose
# feature toggle is off is skipped: the toggle is not animatable, so the value
# is zero for the whole solve and a schedule of zeros is the same result at the
# cost of a per-element array per frame.
#
# Only keys the solver can actually animate appear here. The rest feed the
# hinge, edge and vertex tables that are derived from the faces at build, and
# the solver refuses a schedule for them rather than animating the membrane
# while the hinges stay put.
ANIMATABLE_MATERIAL_KEYS = {
    "pressure": {
        "prop": {"SHELL": "inflate_pressure", "SOLID": "inflate_pressure"},
    },
    "young-mod": {
        "prop": {
            "SHELL": "shell_young_modulus",
            "SOLID": "solid_young_modulus",
            "ROD": "rod_young_modulus",
        },
    },
    "poiss-rat": {
        "prop": {"SHELL": "shell_poisson_ratio", "SOLID": "solid_poisson_ratio"},
    },
    "deformation-damping": {
        "prop": {"SHELL": "deformation_damping", "SOLID": "deformation_damping",
                 "ROD": "deformation_damping"},
    },
    "strain-limit": {
        "prop": {"SHELL": "strain_limit_percent", "ROD": "strain_limit_percent"},
    },
    # Rest-shape scale. The solver rebuilds the inverse rest matrices from the
    # keyed factor every step; a shell's pair rides in the face table, a
    # solid's uniform factor in a per-tetrahedron schedule. Refused beside a
    # strain limit or plasticity (see `refuse_shrink_conflicts`).
    "shrink-x": {
        "prop": {"SHELL": "shrink_x"},
    },
    "shrink-y": {
        "prop": {"SHELL": "shrink_y"},
    },
    "shrink": {
        "prop": {"SOLID": "shrink"},
    },
    # The rest reach the hinge, edge and vertex tables too. The solver
    # re-derives those every frame from the animated faces, so they stay in
    # step instead of holding their build-time values.
    "bend": {
        "prop": {"SHELL": "bend", "SOLID": "bend", "ROD": "bend"},
    },
    "bend-warp": {
        "prop": {"SHELL": "bend_warp"},
    },
    "bend-weft": {
        "prop": {"SHELL": "bend_weft"},
    },
    "warp-scale": {
        "prop": {"SHELL": "warp_scale"},
    },
    "weft-scale": {
        "prop": {"SHELL": "weft_scale"},
    },
    "shear-ratio": {
        "prop": {"SHELL": "shear_ratio"},
    },
    "bending-damping": {
        "prop": {"SHELL": "bending_damping", "SOLID": "bending_damping",
                 "ROD": "bending_damping"},
    },
    "friction": {
        "prop": {"SHELL": "friction", "SOLID": "friction", "ROD": "friction",
                 "PDRD": "friction"},
    },
    "plasticity": {
        "prop": {"SHELL": "plasticity", "SOLID": "plasticity"},
    },
    # A PDRD body's, not its triangles': the frontend routes it into a
    # per-body schedule. Keyed down to 0 it puts the body back on the plain
    # implicit-Euler step, which is how a bouncing body is brought to rest.
    "restitution": {
        "prop": {"PDRD": "pdrd_restitution"},
    },
    "plasticity-threshold": {
        "prop": {"SHELL": "plasticity_threshold", "SOLID": "plasticity_threshold"},
    },
    "bend-plasticity": {
        "prop": {"SHELL": "bend_plasticity"},
    },
    "bend-plasticity-threshold": {
        "prop": {"SHELL": "bend_plasticity_threshold"},
    },
    "bend-recovery": {
        "prop": {"SHELL": "bend_recovery"},
    },
    "bend-friction": {
        "prop": {"SHELL": "bend_friction"},
    },
    # Contact geometry. Their value is not a single slider: a group either
    # authors an absolute distance or a fraction of each object's own
    # bounding-box diagonal, and either way the result is multiplied by world
    # scaling. The branch is resolved per group by `_contact_resolution` below,
    # because sampling one of the two sliders blindly would ship the wrong
    # number whenever the artist used the other. In the second mode the
    # schedule is one series PER OBJECT, since the same fraction is a
    # different length on each.
    #
    # These are the parameters that can ABORT a run when tightened mid-solve:
    # raising an offset can place two already-touching surfaces inside each
    # other's shell, which the solver reports as a non-separated contact rather
    # than resolving. That is correct and is not to be smoothed over with a
    # tolerance; author the change over enough frames for the contact to open.
    "contact-gap": {"resolve": "gap"},
    "contact-offset": {"resolve": "offset"},
}


def _contact_resolution(group, state, which):
    """`(property, scale)` for a group's contact gap or offset, or `(None, 0)`.

    Mirrors the branch `_encode_group_params` takes for the static value, so an
    animated contact distance means the same thing as a static one. The branch
    itself cannot change over the solve: `use_group_bounding_box_diagonal` is
    not animatable, and a SAND group's offset is its seeded grain radius rather
    than a slider at all.

    `scale` is a float for a group that authors an absolute distance, and
    `{uuid: scale}` over every included object for one whose distances follow
    each object's size, where the sampled fraction multiplies that object's
    own diagonal.
    """
    from ..uuid_registry import resolve_assigned
    from .mesh import compute_object_bounding_box_diagonal
    from . import resolve_world_scaling
    from .params import contact_lengths_follow_object_size

    if group.object_type == "SAND":
        return None, 0.0
    if contact_lengths_follow_object_size(group):
        return f"contact_{which}_rat", {
            assigned.uuid: compute_object_bounding_box_diagonal(
                resolve_assigned(assigned)) * resolve_world_scaling(state)
            for assigned in group.assigned_objects
            if assigned.included
        }
    return f"contact_{which}", resolve_world_scaling(state)


def _slot_of(scene, group):
    """The ``object_group_N`` slot holding *group*, which is what an F-curve's
    data path names. This is not ``ObjectGroup.index``."""
    from ...models.groups import get_group_slot_index
    return get_group_slot_index(scene, group.uuid)


def _drop_collinear(times, series, always=()):
    """The samples to keep, so that straight lines between them pass within
    1e-6 of every other sample.

    The solver interpolates linearly between samples, so a slider keyframed
    over a short window and flat elsewhere collapses to a handful of them,
    which matters because every retained sample costs one value per element
    per key on disk.

    `series` maps key -> list of values aligned to `times`; a sample is kept
    when ANY key needs it, and so is every index in `always`. The bound holds
    for a curve of any length, because every dropped sample is compared with
    the line between the samples KEPT around it, never with its neighbors'.
    It is relative to the size of that sample and its two neighbors, with no
    absolute floor: stiffness runs to 1e5 while a damping coefficient sits
    near 1e-6. A run of zeros has a tolerance of zero, which its exact
    interpolation meets.

    One pass: from the last kept sample, `low` and `high` hold the slopes a
    line may have and still pass every sample since, and the sample before the
    first line that does not is kept.
    """
    n = len(times)
    if n <= 2:
        return list(range(n))
    values = np.array(list(series.values()), dtype=np.float64).reshape(len(series), n)
    size = np.abs(values)
    slack = size.copy()
    np.maximum(slack[:, 1:], size[:, :-1], out=slack[:, 1:])
    np.maximum(slack[:, :-1], size[:, 1:], out=slack[:, :-1])
    slack *= 1e-6
    low = np.full(len(series), -np.inf)
    high = np.full(len(series), np.inf)
    keep = [0]

    def restart(index):
        keep.append(index)
        low.fill(-np.inf)
        high.fill(np.inf)

    for j in range(1, n):
        last = keep[-1]
        if times[j] <= times[last]:
            restart(j)
            continue
        slope = (values[:, j] - values[:, last]) / (times[j] - times[last])
        if ((slope < low) | (slope > high)).any():
            last = j - 1
            restart(last)
            slope = (values[:, j] - values[:, last]) / (times[j] - times[last])
        if j == n - 1 or j in always:
            restart(j)
            continue
        reach = slack[:, j] / (times[j] - times[last])
        np.maximum(low, slope - reach, out=low)
        np.minimum(high, slope + reach, out=high)
    return keep


def _track_at_frames(sample_frames, values, frames):
    """`values`, authored at `sample_frames`, evaluated at every entry of `frames`.

    Linear between two samples and constant outside them, which is how both the
    frontend and the solver read a keyed sequence.
    """
    out = []
    for f in frames:
        if f <= sample_frames[0]:
            out.append(values[0])
            continue
        if f >= sample_frames[-1]:
            out.append(values[-1])
            continue
        hi = next(i for i, s in enumerate(sample_frames) if s > f)
        span = sample_frames[hi] - sample_frames[hi - 1]
        alpha = (f - sample_frames[hi - 1]) / span
        out.append(values[hi - 1] + (values[hi] - values[hi - 1]) * alpha)
    return out


# The keys a SOLID can animate. A SOLID's per-frame material values reach only
# its SURFACE triangles, which carry its contact material (the tetrahedra have
# no contact fields), while its elastic material lives on its tetrahedra, which
# have no per-frame table. So friction and the contact distances animate, and
# so does `shrink`, which has a per-tetrahedron schedule of its own; every other
# elastic key is refused rather than shipped to a table nothing reads.
_SOLID_ANIMATED_KEYS = frozenset({"friction", "contact-gap", "contact-offset", "shrink"})

# The group properties holding a keyframable shrink.
_SHRINK_PROPS = ("shrink_x", "shrink_y", "shrink")
# The dampings a stitch line takes from its cloth.
_LINE_DAMPING_PROPS = ("deformation_damping", "bending_damping")


def keyable_material_props(group) -> dict:
    """The group properties a keyframe animates, as ``{property: solver key}``.

    The sliders `encode_param_anim` samples for this group and does not
    refuse: the property its type reads for each key of
    `ANIMATABLE_MATERIAL_KEYS`, the contact gap and offset of the mode the
    group authors them in, nothing for a ROD (no per-frame table reaches a
    rod) and, for a SOLID, only `_SOLID_ANIMATED_KEYS`. The MCP keyframe tools
    offer exactly these, so a key they write is one Transfer samples.
    """
    from .params import contact_lengths_follow_object_size

    obj_type = group.object_type
    if obj_type in ("ROD", "SAND"):
        return {}
    out = {}
    for key, spec in ANIMATABLE_MATERIAL_KEYS.items():
        if "resolve" in spec:
            suffix = "_rat" if contact_lengths_follow_object_size(group) else ""
            prop = f"contact_{spec['resolve']}{suffix}"
        else:
            prop = spec["prop"].get(obj_type)
        if prop is None:
            continue
        if obj_type == "SOLID" and key not in _SOLID_ANIMATED_KEYS:
            continue
        out[prop] = key
    return out


def _keyed(by_path, slot, prop):
    return f"zozo_contact_solver.object_group_{slot}.{prop}" in by_path


def refuse_shrink_conflicts(scene, groups, by_path):
    """Raise ``ValueError`` when a keyframed shrink is set together with what
    it cannot coexist with.

    A keyframed shrink rebuilds the rest shape every step. A strain limit is
    measured against the unshrunk rest shape, so a group keyframing its shrink
    may not enable one, and its stitch lines would keep their first lengths.
    Plasticity commits its creep into the rest shape, and a
    pin tracking its captured deformation streams the rest shape too, as Ease
    In does; the solver rebuilds every element's rest shape at once, so any of
    those on ANY group would be overwritten every step.
    """
    from ...mesh_ops import stitch_line_ops
    from ...models.material_maps import eases_in, pin_tracks_rest_shape
    from ..uuid_registry import resolve_assigned

    shrinking = []
    for group in groups:
        slot = _slot_of(scene, group)
        if slot is None:
            continue
        keyed = [p for p in _SHRINK_PROPS if _keyed(by_path, slot, p)]
        if keyed:
            shrinking.append((group, keyed[0]))
    if not shrinking:
        return
    for group, prop in shrinking:
        if group.object_type == "SHELL" and group.enable_strain_limit:
            raise ValueError(
                iface_(
                    "group '{group}' keyframes '{prop}' and also enables a Strain "
                    "Limit. A strain limit is measured against the unshrunk rest "
                    "shape, so a keyframed shrink and a strain limit cannot be set "
                    "together. Turn off Enable Strain Limit, or remove the shrink "
                    "keyframes."
                ).format(group=group.name, prop=prop)
            )
        for assigned in group.assigned_objects:
            obj = resolve_assigned(assigned)
            if obj is not None and assigned.included and stitch_line_ops.lined(group, obj):
                raise ValueError(
                    iface_(
                        "'{object}' has stitch lines and group '{group}' keyframes "
                        "'{prop}', which the lengths of the lines would not follow. "
                        "Remove the shrink keyframes or the lines."
                    ).format(object=obj.name, group=group.name, prop=prop)
                )
    first, first_prop = shrinking[0]
    for group in groups:
        if group.object_type in ("SHELL", "SOLID") and group.enable_plasticity:
            raise ValueError(
                iface_(
                    "group '{group}' enables Plasticity while group "
                    "'{other_group}' keyframes '{first_prop}'. Plasticity creeps "
                    "the rest shape, and a keyframed shrink rebuilds every rest "
                    "shape in the scene each step, which would erase that creep, "
                    "so the two cannot be set together. Turn off Plasticity, or "
                    "remove the shrink keyframes."
                ).format(
                    group=group.name,
                    other_group=first.name,
                    first_prop=first_prop,
                )
            )
        if eases_in(group):
            raise ValueError(
                iface_(
                    "group '{group}' has Ease In on while group '{other_group}' "
                    "keyframes '{first_prop}'. Both rewrite the rest shape every "
                    "step, so they cannot be set together. Turn off Ease In, or "
                    "remove the shrink keyframes."
                ).format(
                    group=group.name,
                    other_group=first.name,
                    first_prop=first_prop,
                )
            )
        if any(pin_tracks_rest_shape(group, pin) for pin in group.pin_vertex_groups):
            raise ValueError(
                iface_(
                    "group '{group}' has a pin tracking its rest shape while group "
                    "'{other_group}' keyframes '{first_prop}'. Both rewrite the "
                    "rest shape every step, so they cannot be set together. Turn "
                    "off the pin's rest-shape tracking, or remove the shrink "
                    "keyframes."
                ).format(
                    group=group.name,
                    other_group=first.name,
                    first_prop=first_prop,
                )
            )


def refuse_keyed_line_damping(scene, groups, by_path):
    """Raise ``ValueError`` when a group with stitch lines keyframes a damping:
    the solver gives a line its cloth's damping once, when it builds."""
    from ...mesh_ops import stitch_line_ops
    from ..uuid_registry import resolve_assigned

    for group in groups:
        slot = _slot_of(scene, group)
        if slot is None or group.object_type != "SHELL":
            continue
        keyed = [p for p in _LINE_DAMPING_PROPS if _keyed(by_path, slot, p)]
        for assigned in group.assigned_objects if keyed else ():
            obj = resolve_assigned(assigned)
            if obj is not None and assigned.included and stitch_line_ops.lined(group, obj):
                raise ValueError(
                    iface_(
                        "'{object}' has stitch lines and group '{group}' keyframes "
                        "'{prop}', which the lines take only once, at the start. "
                        "Remove the damping keyframes or the lines."
                    ).format(object=obj.name, group=group.name, prop=keyed[0])
                )


def refuse_keyed_poisson_beside_shear(scene, groups, by_path):
    """Raise ``ValueError`` when a group keyframes Poisson's ratio beside its
    Shear Ratio, which is turned into the solver's factor with one value of it."""
    for group in groups:
        slot = _slot_of(scene, group)
        if (slot is not None and group.object_type == "SHELL" and group.enable_shear_ratio
                and _keyed(by_path, slot, "shell_poisson_ratio")):
            raise ValueError(iface_(
                "group '{group}' keyframes Poisson's Ratio while Woven Shear is on. Remove the keyframes, "
                "or turn Woven Shear off"
            ).format(group=group.name))


def encode_param_anim(
    state, groups, fps, start_frame, frame_count, map_schedules=None
):
    """Sample every keyframed material slider across the solve's frame range.

    Returns ``(times, per_group)`` where ``times`` is a list of seconds and
    ``per_group`` maps a group's uuid to ``{solver_key: [value per time]}``.
    Both are empty when nothing in the scene varies a material over time.

    A contact distance that follows each object's size is the one entry with
    another shape, ``{solver_key: {object uuid: [value per time]}}``, because
    the one sampled fraction is a different length on each object.

    `map_schedules` carries what a spatial map keyed over time needs from the
    shared time axis. Its series vote on which times survive decimation and are
    never emitted: the map itself is resolved per element by the frontend.
    """
    scene = bpy.context.scene
    # A curve on any group field outside the sampled set (a material map's
    # own fields included) has already been refused by
    # `curve_refusal.refuse_unsampled_curves`.
    curves = get_id_fcurves(scene)
    if not curves and not map_schedules:
        return [], {}
    by_path = {fc.data_path: fc for fc in curves}

    refuse_shrink_conflicts(scene, groups, by_path)
    refuse_keyed_line_damping(scene, groups, by_path)
    refuse_keyed_poisson_beside_shear(scene, groups, by_path)

    frames = [start_frame + i for i in range(max(1, int(frame_count)))]
    per_group = {}
    witness = {}
    for group in groups:
        slot = _slot_of(scene, group)
        if slot is None:
            continue
        obj_type = group.object_type
        series = {}
        for key, spec in ANIMATABLE_MATERIAL_KEYS.items():
            if "resolve" in spec:
                prop, scale = _contact_resolution(group, state, spec["resolve"])
            else:
                prop, scale = spec["prop"].get(obj_type), None
            if prop is None:
                # The offer has to match the delivery. Blender draws a keyframe
                # control on every material slider, so a group type this key is
                # not sampled for has to say so rather than drop the curve
                # before the lookup and simulate the slider's static value.
                candidates = (
                    set(spec["prop"].values())
                    if "prop" in spec
                    else {f"contact_{spec['resolve']}",
                          f"contact_{spec['resolve']}_rat"}
                )
                drawn = next(
                    (
                        name
                        for name in sorted(candidates)
                        if f"zozo_contact_solver.object_group_{slot}.{name}"
                        in by_path
                    ),
                    None,
                )
                if drawn is not None:
                    raise ValueError(
                        iface_(
                            "group '{group}' keyframes '{drawn}', but a {obj_type} "
                            "group's '{key}' is not animated: the solver carries a "
                            "per-frame material table for triangles only. Remove "
                            "the keyframes, or split the change into separate "
                            "solves."
                        ).format(
                            group=group.name,
                            drawn=drawn,
                            obj_type=obj_type,
                            key=key,
                        )
                    )
                continue
            fcurve = by_path.get(f"zozo_contact_solver.object_group_{slot}.{prop}")
            if fcurve is None:
                continue
            if obj_type == "ROD":
                # The per-frame material tables are written for TRIANGLES only.
                # A rod contributes none, so a sampled schedule would be
                # accepted here, shipped, and then reach no element table.
                raise ValueError(
                    iface_(
                        "group '{group}' keyframes '{prop}', but a ROD group's "
                        "material values are not animated: the solver carries a "
                        "per-frame table for triangles only. Remove the keyframes, "
                        "or split the change into separate solves."
                    ).format(group=group.name, prop=prop)
                )
            if obj_type == "SOLID" and key not in _SOLID_ANIMATED_KEYS:
                raise ValueError(
                    iface_(
                        "group '{group}' keyframes '{prop}', but a SOLID group's "
                        "'{key}' is not animated: its elastic material lives on "
                        "its tetrahedra, which carry no per-frame table (only "
                        "friction and the contact distances, which a SOLID keeps "
                        "on its surface, animate). Remove the keyframes, or split "
                        "the change into separate solves."
                    ).format(group=group.name, prop=prop, key=key)
                )
            if scale is not None:
                # A contact distance is a length. It is resolved against the
                # group's own authoring mode and world scaling by
                # `_contact_resolution`, not by the material conversion.
                sampled = [float(fcurve.evaluate(f)) for f in frames]
                if isinstance(scale, dict):
                    series[key] = {
                        obj_uuid: [value * factor for value in sampled]
                        for obj_uuid, factor in scale.items()
                    }
                else:
                    series[key] = [value * scale for value in sampled]
                continue
            if not gate_open(group, key):
                continue
            series[key] = [
                to_solver_value(group, key, fcurve.evaluate(f)) for f in frames
            ]
        if series:
            per_group[group.uuid] = series

        schedule = (map_schedules or {}).get(group.uuid)
        for key, entry in (schedule or {}).items():
            spec = ANIMATABLE_MATERIAL_KEYS.get(key)
            prop = spec["prop"].get(obj_type) if spec and "prop" in spec else None
            if prop is None:
                raise ValueError(
                    iface_(
                        "group '{group}' keys a '{key}' map over time, but the "
                        "solver carries no schedule for '{key}' on a {obj_type} "
                        "group"
                    ).format(
                        group=group.name,
                        key=key,
                        obj_type=obj_type,
                    )
                )
            base = series.get(key)
            if base is None:
                value = to_solver_value(group, key, getattr(group, prop))
                base = [value] * len(frames)
            target = entry["target"]
            for i, track in enumerate(entry["tracks"]):
                weights = _track_at_frames(entry["frames"], track, frames)
                witness[f"{group.uuid}:{key}:map{i}"] = [
                    b + (target - b) * w for b, w in zip(base, weights)
                ]

    if not per_group and not witness:
        return [], {}

    # One shared time list for the whole scene, so the solver reads a single
    # times.bin. A sample is kept when any group's any key needs it.
    from . import frame_to_time
    times = [max(0.0, frame_to_time(f, fps, start_frame)) for f in frames]
    merged = {}
    for uuid, series in per_group.items():
        for key, values in series.items():
            if isinstance(values, dict):
                # One series per object: each votes on which times survive.
                for obj_uuid, track in values.items():
                    merged[f"{uuid}:{key}:{obj_uuid}"] = track
            else:
                merged[f"{uuid}:{key}"] = values
    merged.update(witness)
    keep = _drop_collinear(times, merged)
    times = [times[i] for i in keep]

    def kept(values):
        if isinstance(values, dict):
            return {obj_uuid: kept(track) for obj_uuid, track in values.items()}
        return [values[i] for i in keep]

    per_group = {
        uuid: {SOLVER_KEY.get(key, key): kept(values) for key, values in series.items()}
        for uuid, series in per_group.items()
    }
    return times, per_group
