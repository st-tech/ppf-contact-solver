# File: intersection_allowances.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The four group-level intersection allowances of issue #138, and which of a
# group's objects each one reaches.
#
# An allowance is a per-OBJECT fact all the way down: the frontend resolves
# each object's three material params into one policy byte per vertex
# (`bin/intersect_policy.bin`). A checkbox that covered the whole group would
# therefore be the WIDER of the two settings the data model supports, and the
# wrong one for the case the feature exists for: a scene usually arrives with
# ONE garment tangled, and covering the whole group buys silence about every
# other object in it as well.
#
# The inter-group allowance is the one that needs the group at all, and only
# to answer which pairs it covers: two objects in DIFFERENT groups. The
# frontend writes that membership next to the policy (`bin/group_vert.bin`),
# while WHICH objects of a group carry the allowance is still per object like
# the other two.
#
# So each allowance carries a subset: an "Apply to All Objects" switch and,
# while it is off, a list naming the objects the allowance reaches. This
# module is the one place the four allowances' property names are spelled,
# so the panel, the operators, the encoder and the MCP surface cannot drift
# into disagreeing about which list belongs to which checkbox.

from __future__ import annotations


class AllowanceSpec:
    """The property names one allowance is stored under.

    `key` is the identifier the operators and the MCP tools take, and the
    solver parameter it feeds is `param_key`. Everything else is an
    ObjectGroup property name.
    """

    __slots__ = (
        "key",
        "label",
        "enable_prop",
        "all_objects_prop",
        "objects_prop",
        "index_prop",
        "param_key",
    )

    def __init__(self, key, label, enable_prop, param_key):
        self.key = key
        self.label = label
        self.enable_prop = enable_prop
        self.all_objects_prop = f"{enable_prop}_all_objects"
        self.objects_prop = f"{enable_prop}_objects"
        self.index_prop = f"{enable_prop}_objects_index"
        self.param_key = param_key


SELF_ALLOWANCE = AllowanceSpec(
    "self",
    "Allow Self-Intersections",
    "allow_self_intersection",
    "allow-self-intersection",
)
INTER_OBJECT_ALLOWANCE = AllowanceSpec(
    "inter_object",
    "Allow Inter-Object Intersections",
    "allow_inter_object_intersection",
    "allow-inter-object-intersection",
)

INTER_GROUP_ALLOWANCE = AllowanceSpec(
    "inter_group",
    "Allow Inter-Group Intersections",
    "allow_inter_group_intersection",
    "allow-inter-group-intersection",
)

# The fourth allowance names no pair by identity. It covers the pairs the
# scene STARTS intersecting with (or closer than their contact offsets): the
# scene-build check links them vertex by vertex and they stay out of contact
# for the whole run, one ring around them included, while every other pair
# keeps full contact. Which of the group's objects it reaches is per object,
# exactly like the other three, and a pair is covered when either side's
# object carries it. Sand is out of its scope: a SAND group is never offered it
# and the encoder refuses one that carries it.
EXISTING_ALLOWANCE = AllowanceSpec(
    "existing",
    "Allow Existing Intersections",
    "allow_existing_intersection",
    "allow-existing-intersection",
)

INTERSECTION_ALLOWANCES = (
    SELF_ALLOWANCE,
    INTER_OBJECT_ALLOWANCE,
    INTER_GROUP_ALLOWANCE,
    EXISTING_ALLOWANCE,
)


def allowance_offered(group, spec: AllowanceSpec) -> bool:
    """Whether *group*'s type can carry *spec* at all.

    Every allowance is offered on every type except Allow Existing
    Intersections on SAND, whose grains form no element the scene-build check
    could find tangled.
    """
    return not (spec is EXISTING_ALLOWANCE and group.object_type == "SAND")


# The two checkboxes a SAND group is never offered: Allow Existing
# Intersections (above) and Allow Rest Proximity, which follows it. The
# encoder refuses a SAND group that carries either one on, telling the artist
# to turn it off, so a group that arrives with one on (switched to SAND while
# it was on, pasted onto, or opened from an older file) has to be able to.
SAND_UNOFFERED_SWITCHES = ("allow_existing_intersection", "allow_rest_proximity")


def unoffered_switch_stuck_on(group, name: str) -> bool:
    """Whether *name* is one of the checkboxes a SAND group is never offered
    and *group* holds it on, which the panel and MCP then draw and take as
    something to turn off, and nothing else."""
    return (
        group.object_type == "SAND"
        and name in SAND_UNOFFERED_SWITCHES
        and bool(getattr(group, name))
    )


def unoffered_switch_refuses_value(group, name: str, value) -> bool:
    """Whether writing *value* to *name* on *group* would turn on one of the
    checkboxes a SAND group is never offered, or pick a fluid simulator for a
    ROD or SAND group, which has none to pick.

    A profile load and a paste carry such a switch as true from a group of
    another Type, and the encoder then refuses the SAND group. They leave it
    as it is instead; turning it off stays possible. A switch takes true or
    1 alike (a file may hold either), so a 1 is a true here.
    """
    from .fluid_sims import influence_refuses_value

    return influence_refuses_value(group, name, value) or (
        group.object_type == "SAND"
        and name in SAND_UNOFFERED_SWITCHES
        and (value is True or (type(value) is int and value == 1))
    )


# What the panel and the MCP surface say about an allowance that is fixed on.
STATIC_SELF_ALWAYS_ALLOWED = (
    "A static object's self-intersections, and its intersections with other "
    "static objects, are always allowed"
)


def allowance_fixed_on(group, spec: AllowanceSpec) -> bool:
    """Whether *spec* is always in force on *group*, whatever is stored.

    True for Allow Self-Intersections on a STATIC group. Every static vertex
    is a collider, at build and in the solver alike, and a pair whose two
    sides are both colliders is never checked or contacted. So a static
    object's own intersections, and those between two static objects, are
    allowed unconditionally. The panel draws the checkbox ticked and grayed
    out, and the MCP surface reports it on and refuses a write, so nothing
    suggests the setting has to be turned on.
    """
    return spec is SELF_ALLOWANCE and group.object_type == "STATIC"

# Operator / MCP enum items, in panel order.
INTERSECTION_ALLOWANCE_ITEMS = [
    (
        SELF_ALLOWANCE.key,
        "Self-Intersections",
        "An overlap of one object with itself",
    ),
    (
        INTER_OBJECT_ALLOWANCE.key,
        "Inter-Object Intersections",
        "An overlap between two different objects",
    ),
    (
        INTER_GROUP_ALLOWANCE.key,
        "Inter-Group Intersections",
        "An overlap between two objects assigned to different groups",
    ),
    (
        EXISTING_ALLOWANCE.key,
        "Existing Intersections",
        "An overlap the scene already has at the start frame",
    ),
]


def allowance_by_key(key: str) -> AllowanceSpec:
    """The spec named by *key*, raising on anything else.

    A caller that mistypes the key would otherwise silently act on the other
    allowance's list, which reads as a UI that drops entries.
    """
    for spec in INTERSECTION_ALLOWANCES:
        if spec.key == key:
            return spec
    raise ValueError(
        f"unknown intersection allowance {key!r}; it is one of "
        + ", ".join(repr(s.key) for s in INTERSECTION_ALLOWANCES)
    )


def allowance_objects(group, spec: AllowanceSpec):
    """The subset collection of *group* for *spec*."""
    return getattr(group, spec.objects_prop)


def allowance_applies_to_all(group, spec: AllowanceSpec) -> bool:
    return bool(getattr(group, spec.all_objects_prop))


def allowance_enabled(group, spec: AllowanceSpec) -> bool:
    return bool(getattr(group, spec.enable_prop))


def allowed_object_uuids(group, spec: AllowanceSpec) -> set[str]:
    """The uuids of the INCLUDED assigned objects *spec* reaches on *group*.

    Empty when the allowance is off. When it applies to all, every included
    assigned object; otherwise the named subset, intersected with the group's
    membership so an entry left behind by a removed object reaches nothing.
    That intersection is what makes a stale entry harmless rather than a way
    to ship an allowance for an object this group no longer holds.
    """
    if not allowance_enabled(group, spec):
        return set()
    member_uuids = {
        assigned.uuid
        for assigned in group.assigned_objects
        if assigned.included and assigned.uuid
    }
    if allowance_applies_to_all(group, spec):
        return member_uuids
    return {
        item.uuid
        for item in allowance_objects(group, spec)
        if item.uuid
    } & member_uuids
