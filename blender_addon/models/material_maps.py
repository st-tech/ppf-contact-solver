# File: models/material_maps.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The material parameters a spatial map may drive, in one place.
#
# Two consumers read this: the EnumProperty on MaterialMapItem, which needs
# explicit numeric ids because it lives on a SAVED PropertyGroup, and the
# encoder, which needs the addon property behind each solver key. Keeping them
# in one table is what stops a map from offering a parameter the encoder cannot
# resolve, which would present as a map the artist can author and the solve
# ignores.

# (solver key, label, description, numeric id)
#
# NUMERIC IDS ARE PERMANENT. Blender stores the number, not the identifier, in
# the .blend, so renumbering silently repoints every saved map at a different
# parameter. Append new entries with the next unused number; never reuse one.
from ..i18n.text import iface_

MATERIAL_MAP_KEYS = [
    ("young-mod", "Young's Modulus", "Membrane stiffness", 1),
    ("bend", "Bending Stiffness", "Isotropic hinge bending stiffness", 2),
    ("friction", "Friction", "Coulomb friction coefficient at contacts", 3),
    ("deformation-damping", "Deformation Damping", "Rayleigh damping on stretch", 4),
    ("bending-damping", "Bending Damping", "Rayleigh damping on bending", 5),
    # Offered by the enum but deliberately WITHOUT a base property below, so a
    # map on it is refused at encode. See MATERIAL_MAP_BASE_PROP for why. The
    # id stays reserved: Blender stores the number, so reusing 6 would repoint
    # every saved map that names it.
    ("pressure", "Inflation Pressure", "Outward pressure along face normals", 6),
    ("strain-limit", "Strain Limit", "Upper bound on tensile strain", 7),
    ("plasticity", "Plasticity Rate", "Stretch plasticity creep rate", 8),
    ("bend-plasticity", "Bend Plasticity Rate", "Bending plasticity creep rate", 9),
    ("bend-warp", "Bending (Warp)", "Extra bending stiffness along UV X", 10),
    ("bend-weft", "Bending (Weft)", "Extra bending stiffness along UV Y", 11),
    ("warp-scale", "Stretch Scale (Warp)", "Factor on stretch stiffness along UV X", 12),
    ("weft-scale", "Stretch Scale (Weft)", "Factor on stretch stiffness along UV Y", 13),
    ("shear-ratio", "Shear Ratio", "Shear stiffness as a share of the stretch stiffness", 14),
    ("shear-limit", "Shear Limit", "Largest angle warp and weft may leave the right angle", 15),
    ("bend-friction", "Bend Friction", "Largest curvature the cloth keeps once let go", 16),
    ("bend-plasticity-share", "Fold Share", "How much of a bend past the Fold Radius stays", 17),
    ("bend-recovery", "Bend Recovery", "Rate at which creases open again", 18),
]

# The addon property each key blends away from, per object type. The map's
# BASE is whatever that property holds (or that frame's animated value), so a
# weight of 0 reproduces the unmapped result exactly.
#
# SHELL, SOLID and ROD appear. A map is reduced to one coefficient per element
# by averaging that element's own vertices, which for a rod is the two ends of
# a segment, and a sand cloud and a PDRD body carry no element table to reduce
# over. A ROD entry names a value a rod segment reads from its own material
# record: bending acts at the vertex between two segments, and the solver
# gives that vertex the mean of the two.
#
# `pressure` is absent on purpose. Its per-face potential is
# E_f = -(P_f / 6) * x0 . (x1 x x2), whose gradient is translation-variant: only
# the SUM over a closed surface is invariant, and that sum telescopes to an
# origin-independent force per vertex only while P is uniform. A map makes P
# vary, and the cancellation stops. Measured on a 5 cm icosphere with P painted
# 20 to 100: per-vertex forces are identical under translation with a uniform P,
# and change by 275% of their peak when the object is moved 1 m, 2202% at 8 m.
# The same painted map would mean something different depending on where the
# artist put the object. Re-offering it needs the pressure force assembled as a
# surface traction (-P_f A_f n_f / 3 per vertex, origin-independent, and equal
# to today's result for uniform P) with a PSD-projected Hessian, not a change
# here.
MATERIAL_MAP_BASE_PROP = {
    "young-mod": {
        "SHELL": "shell_young_modulus",
        "SOLID": "solid_young_modulus",
        "ROD": "rod_young_modulus",
    },
    # A solid's surface hinges carry `type.hinge & 1` and the bending energy
    # skips exactly those, which is why the SOLID panel draws no bend slider.
    # A bend map on a solid would name a value no solid element reads.
    "bend": {"SHELL": "bend", "ROD": "bend"},
    "friction": {"SHELL": "friction", "SOLID": "friction", "ROD": "friction"},
    "deformation-damping": {
        "SHELL": "deformation_damping",
        "SOLID": "deformation_damping",
        "ROD": "deformation_damping",
    },
    "bending-damping": {"SHELL": "bending_damping", "ROD": "bending_damping"},
    "strain-limit": {
        "SHELL": "strain_limit_percent",
        "ROD": "strain_limit_percent",
    },
    # A rod has no stretch plasticity: its registry carries no such key.
    "plasticity": {"SHELL": "plasticity", "SOLID": "plasticity"},
    "bend-plasticity": {"SHELL": "bend_plasticity", "ROD": "bend_plasticity"},
    "bend-recovery": {"SHELL": "bend_recovery", "ROD": "bend_recovery"},
    # Read in the UV frame, which only a triangle carries.
    "bend-warp": {"SHELL": "bend_warp"},
    "bend-weft": {"SHELL": "bend_weft"},
    "warp-scale": {"SHELL": "warp_scale"},
    "weft-scale": {"SHELL": "weft_scale"},
    "shear-ratio": {"SHELL": "shear_ratio"},
    "shear-limit": {"SHELL": "shear_limit_degrees"},
    "bend-friction": {"SHELL": "bend_friction"},
    "bend-plasticity-share": {"SHELL": "fold_share"},
}

# Keys whose UI value is not the solver's value.
MATERIAL_SCALE = {
    "strain-limit": 0.01,  # authored in percent
}

# Keys the solver knows by another name, because it takes another quantity.
SOLVER_KEY = {
    "shear-ratio": "shear-scale",
}

# Keys a feature checkbox switches off. A closed gate means the solver value is
# zero (for a shear ratio: Poisson's ratio's own) for the whole solve, whatever the slider, the keyframe or a map target
# holds.
MATERIAL_GATE = {
    "pressure": "enable_inflate",
    "strain-limit": "enable_strain_limit",
    "plasticity": "enable_plasticity",
    "plasticity-threshold": "enable_plasticity",
    "bend-plasticity": "enable_bend_plasticity",
    "bend-plasticity-threshold": "enable_bend_plasticity",
    "bend-recovery": "enable_bend_plasticity",
    "bend-creep-max-speed": "enable_bend_plasticity",
    "shear-ratio": "enable_shear_ratio",
    "bend-plasticity-share": "keep_folds",
}

# Bend plasticity of a cloth that keeps its folds: a rate high enough to follow
# the bend within a frame. What decides is the threshold.
KEEP_FOLDS_RATE = 1000.0

# The addon property holding a group's density, for the types that carry one.
_DENSITY_PROP = {
    "SOLID": "solid_density",
    "SHELL": "shell_density",
    "ROD": "rod_density",
}

def pin_tracks_rest_shape(group, pin_item) -> bool:
    """Whether `pin_item` streams its captured deformation as `group`'s rest shape.

    The ONE predicate for it, which the encoder, the panel and the refusal
    below all ask: Track Rest-Pose Deformation on a captured pin of a SOLID
    group. The encoder refuses the toggle on a pin that does not hold every
    vertex, so these flags are the whole answer once an encode succeeds.
    """
    return (
        group.object_type == "SOLID"
        and bool(getattr(pin_item, "track_rest_pose_deformation", False))
        and bool(getattr(pin_item, "has_captured_anim", False))
    )


def rest_shape_plasticity_conflict(group, groups=None):
    """`(owner, pin)` for a tracked rest shape that collides with `group`'s
    plasticity, or None.

    Plasticity creeps the rest shape each step and a tracked capture replaces
    it each frame. The solver replaces the rest shape of EVERY element at once
    when it streams a capture, not only the tracked object's, so a tracking pin
    on any group erases the creep of every plastic group in the scene. `groups`
    is the scene's groups; without it only `group`'s own pins are searched.
    """
    if not getattr(group, "enable_plasticity", False):
        return None
    for owner in (groups if groups is not None else [group]):
        for pin_item in owner.pin_vertex_groups:
            if pin_tracks_rest_shape(owner, pin_item):
                return owner, pin_item
    return None


def cut_from_pattern(group) -> bool:
    """Whether a Shell group has an included object whose rest shape is a flat
    pattern: Ease In is offered to such a group only."""
    return group.object_type == "SHELL" and any(
        row.included and row.rest_shape_source == "UV_PATTERN"
        for row in group.assigned_objects)


def eases_in(group) -> bool:
    """Whether the cloth of *group* may start past its Strain Limit and ease
    onto its flat pattern. Without a limit in force there is nothing to ease."""
    return bool(group.ease_in) and cut_from_pattern(group) and gate_open(group, "strain-limit")


def ease_in_conflict(groups):
    """``(easing group, kind, other group, detail)`` for the first setting that
    cannot share a scene with Ease In, or None. The solver replaces the rest
    shape of EVERY element while cloth eases, so another writer of rest shapes
    anywhere in the scene would be overwritten. A keyframed shrink is the
    curves' to tell (`core.encoder.param_anim.refuse_shrink_conflicts`)."""
    easing = next((g for g in groups if eases_in(g)), None)
    if easing is None:
        return None
    for group in groups:
        if group.object_type not in ("SHELL", "SOLID"):
            continue
        if group.enable_plasticity:
            return easing, "PLASTICITY", group, ""
        for pin in group.pin_vertex_groups:
            if pin_tracks_rest_shape(group, pin):
                return easing, "TRACKING", group, pin.name
        for row in group.assigned_objects:
            if row.included and row.rest_shape_source == "SHAPE_KEY_MIX":
                return easing, "SHAPE_KEYS", group, row.name
    return None


# Where a map's weights are read from. NUMERIC IDS ARE PERMANENT, for the same
# reason `MATERIAL_MAP_KEYS`' ids are: this enum lives on a SAVED PropertyGroup.
SOURCE_TYPE_ITEMS = [
    ("VERTEX_GROUP", "Vertex Group", "Read weights from a vertex group", 1),
    ("ATTRIBUTE", "Attribute", "Read weights from a float attribute", 2),
]

# Blender object types a map's weights can be read from, per group type. A
# legacy Curve in a ROD group is absent: its rod vertices are sampled along
# the curve, so no vertex of the rod is a point a weight was authored on.
MAP_OBJECT_TYPES = {
    "SHELL": ("MESH",),
    "SOLID": ("MESH",),
    "ROD": ("MESH", "CURVES"),
}


def enum_items():
    """EnumProperty items for the parameter a map drives."""
    return [(key, label, desc, num) for key, label, desc, num in MATERIAL_MAP_KEYS]


def base_property(key: str, object_type: str):
    """The addon property holding `key`'s base value, or None if the object
    type has no such parameter (a rod has no inflation pressure)."""
    return MATERIAL_MAP_BASE_PROP.get(key, {}).get(object_type)


def density_prop(object_type: str):
    """The addon property holding `object_type`'s density, or None."""
    return _DENSITY_PROP.get(object_type)


def keeps_folds(group) -> bool:
    """Whether Keeps Folds sets the bend plasticity of *group*."""
    return group.object_type == "SHELL" and group.keep_folds


def changing_rest_angle(group):
    """The label of the setting that lets the rest angles of *group* change as
    it bends, or None. They start at the group's Rest Angle, a reference
    included. A reference that is animated writes them at every step, so the
    two do not go together (`core.encoder.mesh._encode_bend_reference_anim`)."""
    if keeps_folds(group):
        return "Keeps Folds"
    if group.object_type in ("SHELL", "ROD") and group.enable_bend_plasticity:
        return "Bend Plasticity"
    return None


def _closed_gate(group, key: str):
    """What closes `key`'s gate on `group`: ``("off", property)``,
    ``"folds"`` or ``"shrunk"``, or None when it is open.

    The one test behind `gate_open` and `gate_reason`, so a gate that is closed
    always has a reason to give.
    """
    if key in ("bend-plasticity", "bend-plasticity-threshold") and keeps_folds(group):
        return "folds"
    if key in ("bend-recovery", "bend-creep-max-speed") and keeps_folds(group):
        return None  # they act on the folds it keeps
    gate = MATERIAL_GATE.get(key)
    if gate is not None and not getattr(group, gate):
        return ("off", gate)
    if key == "shear-limit":
        return _closed_gate(group, "strain-limit")   # it goes with one
    if key == "strain-limit" and group.object_type == "SHELL":
        # The strain-limit solver bakes its rest shape assuming unit scaling,
        # so a shrink factor other than 1 leaves the limit undefined.
        if group.shrink_x != 1.0 or group.shrink_y != 1.0:
            return "shrunk"
    return None


def gate_open(group, key: str) -> bool:
    """Whether `key` reaches the solver as an authored value on `group`."""
    return _closed_gate(group, key) is None


def wants_anisotropic_bending(group) -> bool:
    """Whether `group` asks for directional bending anywhere.

    The sliders are not the whole answer. The natural way to paint anisotropy
    into a region is to leave the slider at zero and give a `bend-warp` or
    `bend-weft` map a positive target, and the solver refuses directional
    bending on a mesh with no UV direction however it was authored. A predicate
    that watched only the sliders would leave that case unwarned until the
    build refused it.
    """
    if group.bend_warp > 0.0 or group.bend_weft > 0.0:
        return True
    return any(
        entry.enabled
        and entry.parameter in ("bend-warp", "bend-weft")
        and entry.target_value > 0.0
        for entry in getattr(group, "material_maps", [])
    )


def starting_shear_limit(group) -> float:
    """The Shear Limit of a Shell group in degrees, the least one where a map
    varies it, or 0.0 for none."""
    if group.object_type != "SHELL" or not gate_open(group, "shear-limit"):
        return 0.0
    mapped = [e.target_value for e in group.material_maps if e.enabled and e.parameter == "shear-limit"]
    return float(min([group.shear_limit_degrees, *mapped]))


def wants_shear_limit(group) -> bool:
    """Whether a Shell group limits its shear, which needs the threads of a UV map."""
    return group.object_type == "SHELL" and gate_open(group, "shear-limit") and group.shear_limit_degrees > 0.0


def wants_woven_scales(group) -> bool:
    """Whether a Shell group treats its threads apart from the plain membrane,
    by slider or by map. A keyframed scale is the solver's to refuse."""
    if group.object_type != "SHELL":
        return False
    if group.enable_shear_ratio or group.warp_scale != 1.0 or group.weft_scale != 1.0:
        return True
    return any(
        entry.enabled and entry.parameter in ("warp-scale", "weft-scale") and entry.target_value != 1.0
        for entry in group.material_maps
    )


def woven_model_refusal(group):
    """Why Transfer refuses the thread settings of *group*, or None: only the
    Baraff-Witkin model has threads. The panel labels them with it too."""
    if group.shell_model == "BARAFF_WITKIN" or not wants_woven_scales(group):
        return None
    return iface_(
        "Group '{group}' uses Woven Shear or a Stretch Scale, which only the "
        "Baraff-Witkin model has. Choose that Model, or turn Woven Shear off and "
        "set both scales to 1"
    ).format(group=group.name)


def gate_reason(group, key: str):
    """Why `key` is switched off on `group`, or None when it is not.

    Names the condition an artist can act on, which is not always the key's own
    checkbox: a shrunk shell and a captured rest shape each close a gate that
    no single boolean describes. Plasticity against a tracked rest shape is
    not a closed gate but a refused encode (`rest_shape_plasticity_conflict`).
    """
    closed = _closed_gate(group, key)
    if closed is None:
        return None
    if closed == "folds":
        return iface_("Keeps Folds is on, which sets the bend plasticity itself")
    if closed == "shrunk":
        return iface_(
            "the shell is shrunk, which leaves the strain limit undefined"
        )
    return iface_("'{gate}' is off").format(gate=closed[1])


def to_solver_value(group, key: str, ui_value: float):
    """`key`'s value in solver units on `group`, or None when its gate is closed.

    One definition for three callers: the group's static parameter, a sampled
    keyframe, and a spatial map's target. A map blends between the first (or the
    second) and the third, so a conversion applied to one end and not the other
    would blend across two different units.
    """
    if not gate_open(group, key):
        return None
    value = float(ui_value) * MATERIAL_SCALE.get(key, 1.0)
    if key == "young-mod":
        prop = density_prop(group.object_type)
        # The solver consumes young-mod density-normalized, as Pa/rho. When the
        # group's field holds a true Young's modulus in pascals instead, divide
        # it here. The density UI minimum is 0.01, so the division is defined.
        if prop is not None and not group.young_mod_density_normalized:
            value = value / float(getattr(group, prop))
    if key == "shear-ratio":
        # The solver scales the shear that Poisson's ratio nu gives, which is
        # 2 nu / (1 - 2 nu) of the stretch.
        nu = float(group.shell_poisson_ratio)
        if nu <= 0.0:
            raise ValueError(
                iface_("Group '{group}': Poisson's Ratio must be above 0 for a Shear Ratio").format(group=group.name))
        value *= (1.0 - 2.0 * nu) / (2.0 * nu)
    return value
