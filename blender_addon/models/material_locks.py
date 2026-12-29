# File: models/material_locks.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The material properties that carry a lock, and what a lock means.
#
# This is exactly the set the solver can vary per frame, which is the same set
# Blender offers a keyframe on (everything else carries options=NOT_ANIMATABLE).
# One list, so the padlock cannot appear beside a property that no schedule can
# drive, and cannot be missing from one that can.
#
# A lock follows Blender's own reading, the one on Transform > Location: it
# guards the value against being changed by a TOOL. Here the tools are the
# material presets and the copy-paste-material operators, which overwrite a
# whole group at once and are exactly what an artist wants a hand-tuned value
# protected from. It does NOT mute an F-curve, matching lock_location, where a
# locked channel still animates; muting is what the curve's own controls are
# for.

# Locks are named after their property (`lock_bend`), not indexed. An index
# would be positional, so inserting a property would silently repoint every
# saved lock, the same hazard the material-map enum ids avoid by being
# permanent. A name has no order to get wrong.
LOCKABLE_MATERIAL_PROPS = (
    "bend",
    "bend_creep_max_speed",
    "bend_friction",
    "bend_friction_range",
    "bend_plasticity",
    "bend_plasticity_threshold",
    "bend_recovery",
    "bend_warp",
    "bend_weft",
    "bending_damping",
    "contact_gap",
    "contact_gap_rat",
    "contact_offset",
    "contact_offset_rat",
    "deformation_damping",
    "fold_radius",
    "fold_share",
    "friction",
    "inflate_pressure",
    "length_factor",
    "pdrd_density",
    "pdrd_restitution",
    "plasticity",
    "plasticity_threshold",
    "rod_density",
    "rod_young_modulus",
    "sand_friction",
    "sand_particle_mass",
    "shear_limit_degrees",
    "shear_ratio",
    "shell_density",
    "shell_poisson_ratio",
    "shell_young_modulus",
    "shrink",
    "shrink_x",
    "shrink_y",
    "skin_poisson_ratio",
    "skin_strain_limit_percent",
    "skin_young_modulus",
    "solid_density",
    "solid_poisson_ratio",
    "solid_young_modulus",
    "stitch_stiffness",
    "strain_limit_percent",
    "warp_scale",
    "weft_scale",
)


# The properties Blender may offer a KEYFRAME on. Strictly the set the encoder
# samples, so the offer and the delivery are the same thing.
#
# Everything in LOCKABLE_MATERIAL_PROPS but not here is a material parameter
# with a padlock and no keyframe, because no transport exists for it:
#
#   density (rod/shell/solid/pdrd) and sand_particle_mass change MASS, which is
#     fixed at build and feeds the inertia term plus the PDRD and grain
#     inertia. Animating it needs a decision about momentum first.
#   length_factor sets a rod's rest LENGTH, an edge prop fixed at build with
#     no per-step upload. (shrink, shrink_x and shrink_y animate: the solver
#     rebuilds the inverse rest matrices from them every step.)
#   sand_friction is a SAND material and the schedules are per-triangle, so a
#     faceless grain cloud has nothing to carry it.
#   stitch_stiffness is resolved per object and applied per stitch ROW, not
#     through a per-element parameter array.
#   bend_creep_max_speed is 0 for no limit, so a curve through 0 would jump
#     from no creep to creep at any speed.
#
# A lock still makes sense for all of those: protecting a value from a preset
# is independent of animating it.
#
# `bl_material_lock_guards` asserts this equals what the encoder can actually
# read. Adding a property here without giving it a sampler entry puts a
# keyframe button in front of the artist that the solve ignores, which is the
# defect this whole branch exists to remove.
ANIMATABLE_MATERIAL_PROPS = (
    "bend",
    "bend_friction",
    "bend_plasticity",
    "bend_plasticity_threshold",
    "bend_recovery",
    "bend_warp",
    "bend_weft",
    "bending_damping",
    "contact_gap",
    "contact_gap_rat",
    "contact_offset",
    "contact_offset_rat",
    "deformation_damping",
    "friction",
    "inflate_pressure",
    "pdrd_restitution",
    "plasticity",
    "plasticity_threshold",
    "rod_young_modulus",
    "shear_ratio",
    "shell_poisson_ratio",
    "shell_young_modulus",
    "shrink",
    "shrink_x",
    "shrink_y",
    "solid_poisson_ratio",
    "solid_young_modulus",
    "strain_limit_percent",
    "warp_scale",
    "weft_scale",
)


def lock_name(prop: str) -> str:
    """The lock boolean guarding `prop`."""
    return f"lock_{prop}"


def is_locked(group, prop: str) -> bool:
    """Whether `prop` is locked on `group`.

    False for a property with no lock, so a caller can ask about any property
    without first checking whether it is lockable.
    """
    return bool(getattr(group, lock_name(prop), False))


def locked_props(group) -> set:
    """Every locked property on `group`."""
    return {p for p in LOCKABLE_MATERIAL_PROPS if is_locked(group, p)}


def unlocked_values(values: dict, group) -> dict:
    """`values`, keyed by property, less every entry that would write a locked
    property of `group`.

    The rule every tool that writes many material values at once follows, a
    material profile and a Type switch as much as a preset or a paste: a
    padlocked value is left as it is. A key that names no lockable property
    passes.
    """
    locked = locked_props(group)
    return {key: value for key, value in values.items() if key not in locked}
