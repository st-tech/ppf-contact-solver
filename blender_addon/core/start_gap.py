# File: start_gap.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# The starts the build or the solver refuses for a length alone, whatever lies
# around: a contact gap too small for the step to solve, and an edge shorter
# than the contact offsets of its two ends.

from __future__ import annotations

import numpy as np

from .contact_gap import GapParticipant, _smallest_pair, refuse_unsolvable_gaps
from .contact_gap_limit import resolve_gap_limit

# Triangles of an edge finding that a click selects and the viewport marks.
_MARKED = 100


def _narrowest(points, elements) -> int:
    """The element whose own width is least. A limit holds every neighbor of a
    sliver to the same bound, so the bound alone does not say where it is."""
    corners = points[elements]
    if elements.shape[1] == 2:
        return int(np.argmin(np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1)))
    longest = np.linalg.norm(corners - corners[:, [1, 2, 0]], axis=2).max(axis=1)
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    return int(np.argmin(area / np.where(longest > 0.0, longest, 1.0)))


def _longest_step(state) -> float:
    """``contact_gap.longest_step`` of the parameters the scene will send."""
    from .encoder import resolve_solver_fps

    steps = [float(state.step_size)]
    for item in state.dyn_params:
        if item.param_type == "STEP_SIZE":
            steps += [float(k.scalar_value) for i, k in enumerate(item.keyframes) if i and not k.use_hold]
    return min(max(steps), 1.0 / resolve_solver_fps(state))


def _gaps(context, state, pieces, start, not_checked):
    """``{object uuid: smallest authored gap over the run}``, in solver units."""
    from .encoder import resolve_solver_fps, resolve_world_scaling
    from .encoder.param_anim import encode_param_anim
    from .encoder.params import contact_lengths_follow_object_size, object_contact_lengths

    scale = resolve_world_scaling(state)
    groups = list({p.group.uuid: p.group for p in pieces}.values())
    try:
        _times, animated = encode_param_anim(
            state, groups, resolve_solver_fps(state), start, int(state.frame_count))
    except ValueError as exc:
        not_checked.append(("animated contact gaps", str(exc)))
        animated = {}
    out = {}
    for piece in pieces:
        assigned = piece.assigned
        gap = object_contact_lengths(piece.group, assigned, scale)[0]
        values = animated.get(piece.group.uuid, {}).get("contact-gap", [])
        if isinstance(values, dict):
            values = values.get(piece.uuid, [])
        gap = min([gap, *(float(v) for v in values)])
        base = (piece.group.contact_gap_rat if contact_lengths_follow_object_size(piece.group)
                else piece.group.contact_gap)
        for item in piece.group.material_maps:
            if item.parameter == "contact-gap" and item.enabled and base > 0.0:
                target = object_contact_lengths(piece.group, assigned, scale)[0] * item.target_value / base
                if target < _longest_step(state) / 4096.0 <= gap:
                    not_checked.append((piece.obj.name, "its Contact Gap map, whose Target is too small to solve"))
        out[piece.uuid] = gap
    return out


def unsolvable(context, state, pieces, start, faulty, not_checked) -> list:
    """The build's smallest-solvable-gap rule, as ``refused`` rows."""
    from ..models.groups import contact_gap_limit_fraction
    from ..models.intersection_allowances import (
        INTER_GROUP_ALLOWANCE, INTER_OBJECT_ALLOWANCE, SELF_ALLOWANCE, allowance_applies_to_all,
        allowance_enabled, allowed_object_uuids)
    from .encoder import resolve_world_scaling

    if state.disable_contact:
        return []
    scale = resolve_world_scaling(state)
    gaps = _gaps(context, state, pieces, start, not_checked)

    def allows(piece, spec):
        return allowance_enabled(piece.group, spec) and (
            allowance_applies_to_all(piece.group, spec) or piece.uuid in allowed_object_uuids(piece.group, spec))

    participants, spots = [], {}
    for piece in pieces:
        collider = piece.group.object_type == "STATIC" and piece.static
        rigid = piece.group.object_type == "PDRD"
        self_allowed = allows(piece, SELF_ALLOWANCE)
        gap, limit = gaps[piece.uuid], ""
        fraction = contact_gap_limit_fraction(piece.group)
        elements = piece.tri if piece.rod is None else piece.rod
        if fraction and not self_allowed and len(elements):
            held = resolve_gap_limit(fraction, piece.points * scale, elements, piece.offset * scale)
            tightest = held.tightest()
            if tightest is not None and held.bound[tightest] < gap:
                gap, limit = float(held.bound[tightest]), held.describe(tightest)
                spots[piece.obj.name] = elements[_narrowest(piece.points, elements)]
        participants.append(GapParticipant(
            label=piece.obj.name, gap=gap,
            role="collider" if collider else "rigid" if rigid else "solved",
            own_pairs=not (collider or rigid or self_allowed),
            cross_pairs=not (allows(piece, INTER_OBJECT_ALLOWANCE) or allows(piece, INTER_GROUP_ALLOWANCE)),
            limit=limit))
    try:
        refuse_unsolvable_gaps(participants, _longest_step(state))
    except ValueError as exc:
        members = [m.label for m in _smallest_pair(participants)[1]]
        name = next((m for m in members if m in spots), members[0])
        row = {"object": name, "why": str(exc), "pick": "fine"}
        if name in spots:
            piece = next(p for p in pieces if p.obj.name == name)
            corners = spots[name].tolist()
            faulty["refused"].append(piece.points[(corners + corners)[:3]].tolist())
            row["vertices"] = {name: sorted(corners)}
        else:
            row["vertices"] = {name: None}
        return [row]
    return []


def short_edges(state, pieces, label, base, faulty) -> list:
    """Edges shorter than the contact offsets of their two ends, which are in
    contact with each other like any two vertices: ``refused`` rows."""
    from ..models.intersection_allowances import (
        SELF_ALLOWANCE, allowance_applies_to_all, allowance_enabled, allowed_object_uuids)

    if state.disable_contact:
        return []
    rows = []
    for k, piece in enumerate(pieces):
        group = piece.group
        if piece.rod is not None or piece.offset <= 0.0 or group.object_type in ("STATIC", "PDRD"):
            continue
        if allowance_enabled(group, SELF_ALLOWANCE) and (
                allowance_applies_to_all(group, SELF_ALLOWANCE)
                or piece.uuid in allowed_object_uuids(group, SELF_ALLOWANCE)):
            continue
        edges = np.unique(np.sort(piece.tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
        ends = piece.points[edges]
        length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
        welded = label[edges + base[k]]
        short = np.flatnonzero((length < 2.0 * piece.offset) & (welded[:, 0] != welded[:, 1])
                               & ~piece.pinned[edges].all(axis=1))
        if not len(short):
            continue
        worst = short[np.argmin(length[short])]
        marked = edges[short[:_MARKED]]
        faulty["refused"].extend(piece.points[marked[:, [0, 1, 1]]].tolist())
        rows.append({"object": piece.obj.name,
                     "why": f"{len(short)} edges are shorter than their contact offsets allow: vertices "
                            f"{edges[worst][0]} and {edges[worst][1]} are {length[worst]:.3e} apart, and the "
                            f"two Contact Offsets add up to {2.0 * piece.offset:.3e}. Lower the Contact "
                            "Offset or remove the short edge",
                     "pick": "short", "vertices": {piece.obj.name: sorted(set(marked.ravel().tolist()))}})
    return rows
