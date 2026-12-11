# File: center_vertex.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The vertex a pin operation's VERTEX center names. A SPIN or SCALE in VERTEX
# mode stores a vertex index of the pin's own object, and Transfer reads that
# vertex's position as the center. The index is a plain number, so it can name
# a vertex the object does not have: typed past the last one, copied or loaded
# from a pin of a larger object (the pin clipboard, a PIN profile), or left
# behind when the mesh lost vertices. Transfer refuses such an index by name;
# MCP refuses the call that would store one, so nothing is written.
#
# -1 is the unset value the property starts at. Transfer refuses it with its
# own message ("pick a vertex in Edit Mode"), and the tools accept it, as the
# panel does, since it is what an operation added before a pick holds.

from __future__ import annotations

from ..i18n.text import iface_

UNSET = -1


def control_point_count(obj) -> int:
    """How many points *obj* numbers a pin's vertex indices over: a mesh's
    vertices, a Hair Curves object's points, a curve's control points across
    its splines in order."""
    if obj.type == "MESH":
        return len(obj.data.vertices)
    if obj.type == "CURVES":
        return len(obj.data.points)
    if obj.type == "CURVE":
        return sum(
            len(s.bezier_points) if s.type == "BEZIER" else len(s.points)
            for s in obj.data.splines
        )
    return 0


def index_refusal(field: str, index: int, obj) -> str | None:
    """Why *index* names no point of *obj*, or None when it names one or is
    the unset value."""
    if index == UNSET:
        return None
    count = control_point_count(obj)
    if 0 <= index < count:
        return None
    return iface_(
        "{field} {index} names no vertex of '{object}', which has {count} "
        "(0..{last})"
    ).format(field=field, index=index, object=obj.name, count=count,
             last=count - 1)


def center_vertex_refusals(op, obj, what: str) -> list[str]:
    """The VERTEX centers of pin operation *op* that name no point of *obj*.

    Only the center the operation reads is judged: a SPIN's spin center and a
    SCALE's scale center, each while its mode is VERTEX. *op* may be the
    stored operation or a view of the one a call would leave
    (``direction_pairs.Resulting``).
    """
    out = []
    for prefix in ("spin", "scale"):
        if op.op_type != prefix.upper():
            continue
        if getattr(op, f"{prefix}_center_mode") != "VERTEX":
            continue
        refusal = index_refusal(
            f"{prefix}_center_vertex", int(getattr(op, f"{prefix}_center_vertex")), obj)
        if refusal:
            out.append(iface_("{what}: {refusal}.").format(what=what, refusal=refusal))
    return out


def pin_object(pin_item):
    """The object a pin row names, or None when no object answers to it."""
    from .uuid_registry import get_object_by_uuid

    if not pin_item.object_uuid:
        return None
    return get_object_by_uuid(pin_item.object_uuid)


def ops_data_refusals(ops, op_struct, obj, where: str) -> list[str]:
    """``center_vertex_refusals`` for the pin operations a profile entry
    would build on a pin of *obj*, judged on their dicts."""
    from .direction_pairs import _entry_view, rna_defaults

    defaults = rna_defaults(op_struct)
    out = []
    for i, data in enumerate(ops or []):
        if isinstance(data, dict):
            out.extend(center_vertex_refusals(
                _entry_view(data, defaults), obj,
                iface_("{where}, operation {index}").format(where=where, index=i)))
    return out


def embedded_pins_refusals(pins, group, op_struct) -> list[str]:
    """``ops_data_refusals`` for the pins a MATERIAL entry embeds, each judged
    against the object of the pin of *group* it would be applied to, matched
    as ``profile.apply_pin_profiles`` matches it. A pin the group does not
    hold, or keeps for its own motion, is not written, so it is not judged."""
    from ..models.groups import decode_vertex_group_identifier
    from .profile import pin_motion_refusal

    by_uuid = {}
    by_name = {}
    for item in group.pin_vertex_groups:
        _, vg_name = decode_vertex_group_identifier(item.name)
        if item.object_uuid and vg_name:
            by_uuid[(item.object_uuid, vg_name)] = item
        by_name[item.name] = item
    out = []
    if not isinstance(pins, dict):
        return []
    for pin_key, pin_data in pins.items():
        if not isinstance(pin_data, dict):
            continue
        target = None
        obj_uuid = pin_data.get("object_uuid", "")
        vg_name = pin_data.get("vg_name", "")
        if obj_uuid and vg_name:
            target = by_uuid.get((obj_uuid, vg_name))
        if target is None:
            target = by_name.get(pin_key)
        if target is None:
            continue
        ops = pin_data.get("operations")
        if not isinstance(ops, list) or pin_motion_refusal(
                target, [op.get("op_type") for op in ops if isinstance(op, dict)]):
            # Kept as it is (apply_pin_profiles), so nothing is written to it.
            continue
        obj = pin_object(target)
        if obj is None:
            continue
        out.extend(ops_data_refusals(
            ops, op_struct, obj,
            iface_("The profile's pin '{pin}'").format(pin=pin_key)))
    return out
