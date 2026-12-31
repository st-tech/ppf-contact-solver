# File: groups.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Pure data-access functions for object groups.
# Extracted from ui/state.py to break core/ → ui/ dependency.

import contextlib
import functools
import re

import bpy  # pyright: ignore

from .enum_props import dynamic_enum_items
from ..i18n.text import iface_

N_MAX_GROUPS = 32
_ADDON_NAMESPACE = "zozo_contact_solver"


def get_addon_data(scene=None):
    """Return the addon's root PropertyGroup for the given scene.

    This is the single place that knows the attribute name on ``bpy.types.Scene``.
    All other code should call this instead of hard-coding the namespace.

    Args:
        scene: A Blender scene.  Defaults to ``bpy.context.scene``.
    """
    if scene is None:
        scene = bpy.context.scene
    return getattr(scene, _ADDON_NAMESPACE)


def has_addon_data(scene=None):
    """Return True when the addon's root PropertyGroup is registered on *scene*.

    Panel ``poll()`` methods use this to avoid dereferencing the state
    during transitions (initial addon register, fresh .blend load_post
    before handlers have wired up).
    """
    if scene is None:
        scene = bpy.context.scene
    if scene is None:
        return False
    return hasattr(scene, _ADDON_NAMESPACE)


def invalidate_overlays():
    """Bump overlay version and tag all viewports for redraw."""
    try:
        root = get_addon_data()
        root.state.overlay_version += 1
    except Exception:
        pass
    from ..core.utils import redraw_all_windows
    redraw_all_windows("VIEW_3D")


# Centralized default values for ObjectGroup properties
# This ensures single source of truth for all defaults
OBJECT_GROUP_DEFAULTS = {
    # Core group properties
    "active": False,
    "name": "",  # Empty name shows "Group N" in UI
    # Object type and models
    "object_type": "SOLID",
    "solid_model": "ARAP",
    "shell_model": "BARAFF_WITKIN",
    "rod_model": "ARAP",
    # Density values
    "solid_density": 100.0,
    "shell_density": 1.0,
    "rod_density": 1.0,
    # Young's modulus values
    "solid_young_modulus": 500.0,
    "shell_young_modulus": 1000.0,
    "rod_young_modulus": 10000.0,
    # Whether the Young's modulus field is a density-normalized value (Pa/rho,
    # the solver's native convention). True (default) sends it unchanged; False
    # treats it as a true modulus in pascals and the encoder divides by density.
    "young_mod_density_normalized": True,
    # Poisson's ratio values
    "solid_poisson_ratio": 0.35,
    "shell_poisson_ratio": 0.35,
    # Material properties
    "friction": 0.5,
    # Contact parameters
    "contact_gap": 0.001,
    "contact_offset": 0.0,
    "use_group_bounding_box_diagonal": True,
    "contact_gap_rat": 0.001,
    "contact_offset_rat": 0.0,
    # Percentage of the room an object's own mesh leaves between neighbors
    # that its contact gap may reach. The encoder divides by 100 for the
    # solver wire value.
    "contact_gap_limit_percent": 25.0,
    # Solid-specific parameters
    "shrink": 1.0,
    # PDRD-specific parameter: volumetric density. The body moves
    # exactly rigidly; its asset stays a Tri surface mesh and no
    # tetrahedralization is performed for PDRD bodies.
    "pdrd_density": 100.0,
    # PDRD coefficient of restitution: 0 is the solver's ordinary implicit step
    # (no bounce), 1 asks for an elastic one. Approximate; see the tooltip.
    "pdrd_restitution": 0.0,
    # SAND-specific parameters. A SAND group is a faceless mesh of loose
    # vertices (grain centers); the grains share one radius and a
    # volumetric density, plus an inter-grain friction coefficient.
    "sand_grain_radius": 0.02,
    "sand_particle_mass": 1.0,
    "sand_friction": 0.0,
    # STATIC-specific parameters. A STATIC collider's vertices are driven by
    # pin operations, and an ordinary pin is an exact Dirichlet boundary
    # condition: the collider tracks its animation to round-off and cannot be
    # pushed off it, whatever the contact force. Enabling soft constraints
    # swaps those pins for Hookean springs, so a vertex carries
    # `force = k * (target - x)` and yields where the contact pushes harder
    # than `k`. `soft_constraint_stiffness` IS that `k`, and it must stay
    # strictly positive: a pin whose pull weight reaches zero is classified as
    # a fix, which would silently restore the hard constraint the checkbox
    # asked to remove.
    "enable_soft_constraint": False,
    # Measured on a rigged character with a draped garment (the scene this
    # feature was built for), sweeping 0.1 / 1 / 10 / 100 / 1000: 0.1 is too
    # soft and the collider deforms into an intersection, 1 completes but
    # gives up 33 mm at the worst contact, and 1000 starts costing Newton
    # iterations as it approaches the exact pin it replaces. 10 sits mid-range,
    # holds the collider to 0.08 mm mean / 8 mm worst-case, and solves as
    # cheaply as an exact pin does. It is a starting point, not a constant: the
    # right value scales with how hard the scene's contacts push.
    "soft_constraint_stiffness": 10.0,
    # Rod-specific parameters (1D analog of shell shrink_x / solid shrink)
    "length_factor": 1.0,
    # The tetrahedralizer backend (fTetWild / TetGen) and its per-field
    # overrides are per-object now; their defaults live on the
    # AssignedObject property definitions (see ui/state_types.py).
    # Shell-specific parameters
    "enable_strain_limit": False,
    # Percentage of rest length (5.0 == 5% allowed stretch). Encoder divides
    # by 100 for the solver wire value.
    "strain_limit_percent": 5.0,
    "shear_limit_degrees": 0.0,
    "ease_in": False,
    "bend": 10.0,
    # Stiffness-proportional Rayleigh damping coefficients (seconds). 0.0
    # disables damping. deformation_damping damps stretch/membrane/solid
    # motion; bending_damping damps shell/rod bending (usually smaller).
    "deformation_damping": 0.0,
    "bending_damping": 0.0,
    # Directional bending, added on top of `bend`. Both default to 0.0, which
    # adds nothing, so a group that never touches this reaches the solver
    # exactly as it did before the feature existed.
    "bend_warp": 0.0,
    "bend_weft": 0.0,
    # Factors on the membrane along warp, along weft and in shear. 1 each is
    # the plain Baraff-Witkin material.
    "warp_scale": 1.0,
    "weft_scale": 1.0,
    # Shear over stretch, set apart from Poisson's ratio while the switch is on.
    "enable_shear_ratio": False,
    "shear_ratio": 0.05,
    # Intersection allowances (issue #138). All four default off, so a group
    # that never touches them reaches the solver exactly as it did before.
    "allow_self_intersection": False,
    "allow_inter_object_intersection": False,
    "allow_inter_group_intersection": False,
    "allow_existing_intersection": False,
    # Each allowance reaches every object of the group until the user narrows
    # it to a named subset. True keeps a group that ignores the subset list
    # behaving as the checkbox alone always has, which is also what a `.blend`
    # written before the list reads back.
    "allow_self_intersection_all_objects": True,
    "allow_inter_object_intersection_all_objects": True,
    "allow_inter_group_intersection_all_objects": True,
    "allow_existing_intersection_all_objects": True,
    # Allow Rest Proximity: a checkbox, off, and the distance it ships while
    # on, in Blender units. Off ships 0.0, so a group that never touches it
    # reaches the solver exactly as before.
    "allow_rest_proximity": False,
    "rest_proximity_distance": 0.001,
    "shrink_x": 1.0,
    "shrink_y": 1.0,
    "enable_inflate": False,
    "inflate_pressure": 0.0,
    # A solid's skin: off, and the surface stretch stiffness it ships while
    # on, in pascals like an undensity-normalized shell Young's modulus. Off
    # ships 0.0, so a group that never touches it reaches the solver as before.
    "enable_skin": False,
    "skin_young_modulus": 1000.0,
    "skin_poisson_ratio": 0.35,
    # A solid skin's own strain limit, as a percentage like `strain_limit_percent`.
    # Off ships 0.0, which is no limit.
    "enable_skin_strain_limit": False,
    "skin_strain_limit_percent": 5.0,
    "force_field_weight": 1.0,
    "fluid_sim": "",  # none
    # One strand of a rod, in meters: a hair.
    "strand_diameter": 0.00008,
    "enable_plasticity": False,
    "plasticity": 0.5,
    "plasticity_threshold": 0.0,
    "enable_bend_plasticity": False,
    "keep_folds": False,
    "fold_radius": 0.0125,
    "fold_share": 1.0,
    "bend_friction": 0.0,
    "bend_friction_range": 10.0,
    "bend_plasticity": 0.5,
    "bend_plasticity_threshold": 0.0,
    "bend_recovery": 0.0,
    "bend_creep_max_speed": 0.0,
    "bend_rest_angle_source": "FLAT",
    # Direct stiffness factor for the loose-edge stitch force: the solver
    # scales the stitch gradient and Hessian by this value, with no mass or
    # dt normalization. Raise it to hold seams harder under gravity/collision
    # loads; lower it to let light (rod) vertices articulate more freely.
    "stitch_stiffness": 1.0,
    "stitch_weld": False,
    # UI visibility flags
    "show_parameters": False,
    "show_overlay_color": True,
    "show_stats": False,
    "show_pin": False,
    "show_group": True,
    "show_pdrd_hinge": False,
    "pdrd_hinge_visualize": True,
    "preview_lock_translation": False,
    "preview_velocity": False,
    "use_collision_windows": False,
    # Profile files. Reset with the rest, or a group made in a deleted
    # group's slot would show that group's file and entry, and Reload or Save
    # would act on it.
    "material_profile_path": "",
    "pin_profile_path": "",
    # Pin overlay settings
    "pin_overlay_size": 12.0,
    # Collection indices
    "assigned_objects_index": -1,
    "pin_vertex_groups_index": -1,
}


# Icons by ObjectGroup.object_type, the single source for the type set.
# Each entry carries two role-specific icons: "header" is the group-type
# badge drawn once on the group header (panels.py); "object" is the
# per-object glyph drawn beside each assigned object name (ui_lists.py).
# The two vocabularies are intentionally distinct; do not collapse them.
GROUP_TYPE_ICONS = {
    "SOLID": {"header": "MESH_CUBE", "object": "MESH_CUBE"},
    "SHELL": {"header": "SURFACE_DATA", "object": "OUTLINER_OB_SURFACE"},
    "ROD": {"header": "CURVE_DATA", "object": "VIEW_ORTHO"},
    "STATIC": {"header": "FREEZE", "object": "OBJECT_ORIGIN"},
    "PDRD": {"header": "MESH_ICOSPHERE", "object": "MESH_ICOSPHERE"},
    "SAND": {"header": "PARTICLE_DATA", "object": "PARTICLE_DATA"},
}


def get_object_type(object_type):
    intensity = 0.75
    alpha = 0.75
    if object_type == "STATIC":
        color = (0.0, 0.0, intensity, alpha)
    elif object_type == "SHELL":
        color = (0.0, intensity, 0.0, alpha)
    elif object_type == "SOLID":
        color = (intensity, 0.0, 0.0, alpha)
    elif object_type == "ROD":
        color = (intensity, intensity, 0.0, alpha)  # Yellow for rod
    elif object_type == "PDRD":
        color = (intensity, 0.0, intensity, alpha)  # Magenta for PDRD
    elif object_type == "SAND":
        color = (intensity, 0.5 * intensity, 0.0, alpha)  # Tan/orange for sand
    else:
        color = (0.0, 0.0, 0.0, alpha)
    return color


def sand_radius_source_object(group):
    """First included SAND object carrying a stamped ``grain_radius``.

    The Convert op stamps the user-chosen radius on each object it converts;
    that stamped value is the locked source of truth for both the rendered
    sphere and the contact skin. Returns the Blender object, or None if no
    included object has been converted yet (so the group's
    ``sand_grain_radius`` fallback applies).
    """
    from ..core.uuid_registry import get_object_by_uuid

    for obj_ref in group.assigned_objects:
        if not obj_ref.included or not obj_ref.uuid:
            continue
        obj = get_object_by_uuid(obj_ref.uuid)
        if obj is not None and obj.get("grain_radius"):
            return obj
    return None


def group_missing_uv_object(group):
    """First included object in *group* whose mesh carries no UV map.

    Anisotropic bending reads each hinge edge's direction in the UV material
    frame, so an object with no UV has no direction to read and the scene build
    rejects it. Returns the offending Blender object, or None when every
    included object has one. Used by the panel to say so before a run rather
    than after the build fails.
    """
    from ..core.uuid_registry import get_object_by_uuid

    for obj_ref in group.assigned_objects:
        if not obj_ref.included or not obj_ref.uuid:
            continue
        obj = get_object_by_uuid(obj_ref.uuid)
        if obj is None or obj.type != "MESH":
            continue
        if not obj.data.uv_layers:
            return obj
    return None


def sand_seeded_radius(group):
    """Locked grain radius for a SAND group.

    The Convert op stamps the user-chosen radius on the object as
    ``grain_radius`` and derives the non-overlapping seeding spacing from
    it, so that value is the single source of truth for both the rendered
    sphere and the contact skin. Returns the first included converted object's
    stamped radius, falling back to the group's ``sand_grain_radius`` for an
    object converted before the radius was stamped. Returns a float.
    """
    obj = sand_radius_source_object(group)
    if obj is not None:
        return float(obj["grain_radius"])
    return float(group.sand_grain_radius)


def sand_radius_conflict(group):
    """The grain radii a SAND group's objects disagree on, or None.

    The group reaches the solver as ONE contact offset, the grain radius
    ``sand_seeded_radius`` returns, so every converted object in it must have
    been converted at that radius. A second radius would be solved at the
    first one's skin, overlapping or separating grains seeded for another.
    Returns ``[(object name, radius), ...]``, one per distinct radius, when
    they disagree.
    """
    from ..core.uuid_registry import get_object_by_uuid

    first_by_radius = {}
    for obj_ref in group.assigned_objects:
        if not obj_ref.included or not obj_ref.uuid:
            continue
        obj = get_object_by_uuid(obj_ref.uuid)
        if obj is None or not obj.get("grain_radius"):
            continue
        first_by_radius.setdefault(float(obj["grain_radius"]), obj.name)
    if len(first_by_radius) <= 1:
        return None
    return [(name, radius) for radius, name in sorted(first_by_radius.items())]


# The SHELL model identifier the Model picker no longer offers. Its item keeps
# slot 0 of ``ObjectGroup.shell_model`` with an empty name, so a .blend or a
# material profile saved with it still loads it as this identifier.
# The group types that carry a local gap limit: every type with a mesh to
# measure. A SAND grain has none. On a SOLID, SHELL or ROD the limit keeps a
# mesh's own neighbors out of contact at rest, the contact locking of
# Gomez-Nogales et al., "Unlocking Thickness Modeling for Codimensional Contact
# Simulation" (arXiv:2510.10256). A STATIC collider and a PDRD body form no
# pair among their own elements, and there it keeps the gap at the scale of
# the mesh, so a gap taken from a large object's bounding box diagonal does
# not reach far past its elements.
CONTACT_GAP_LIMIT_TYPES = ("SOLID", "SHELL", "ROD", "STATIC")


def contact_gap_limit_fraction(group) -> float:
    """``group``'s local gap limit as the fraction the solver takes."""
    # A rigid body has no contact with itself, so no limit guards anything
    # there and one would only shrink the gap it asks for. 0 is no limit.
    if group.object_type == "PDRD":
        return 0.0
    return float(group.contact_gap_limit_percent) / 100.0


WITHDRAWN_SHELL_MODEL = "STABLE_NEOHOOKEAN"


def withdrawn_shell_model_refusal(group):
    """Why *group* cannot be transferred with its SHELL Model, or None.

    A SHELL group holding ``WITHDRAWN_SHELL_MODEL`` is refused at encode
    with this sentence rather than run as another model, and the panel
    labels the picker whenever this answers, so both ask one predicate.
    """
    if group.object_type != "SHELL" or group.shell_model != WITHDRAWN_SHELL_MODEL:
        return None
    return (
        iface_(
            "Group '{group}' is a Shell group whose Model is Stable NeoHookean, "
            "which the Model picker does not offer for shells; a .blend or "
            "material profile saved with it still loads it. Choose ARAP or "
            "Baraff-Witkin as the group's Model."
        ).format(group=group.name)
    )


@dynamic_enum_items
def get_vertex_group_items(self, _):
    from ..core.uuid_registry import index_memo

    # A panel draw asks for them several times.
    return index_memo(("vertex group items", self.as_pointer()),
                      lambda: _vertex_group_items(self))


def _vertex_group_items(self) -> list:
    from ..core.uuid_registry import get_object_by_uuid, object_index

    items = []
    names_seen = set()
    with object_index():
        members = [
            get_object_by_uuid(obj_ref.uuid) if obj_ref.uuid else None
            for obj_ref in self.assigned_objects
        ]
    for obj in members:
        if obj and obj.type == "MESH":
            for vg in obj.vertex_groups:
                name = f"[{obj.name}][{vg.name}]"
                identifier = encode_vertex_group_identifier(obj.name, vg.name)
                description = f"Vertex group {vg.name} of {obj.name}"
                if identifier not in names_seen:
                    items.append((identifier, name, description))
                    names_seen.add(identifier)
        elif obj and obj.type == "CURVES":
            # A Hair Curves object has no vertex groups: its pins are its
            # boolean and float point attributes, plus the roots, which are
            # derived.
            from ..core.hair_curves import ROOTS_PIN_NAME, pin_names
            for pin_name in pin_names(obj):
                name = f"[{obj.name}][{pin_name}]"
                identifier = encode_vertex_group_identifier(obj.name, pin_name)
                description = (
                    f"First segment of every curve of {obj.name}"
                    if pin_name == ROOTS_PIN_NAME
                    and obj.data.attributes.get(pin_name) is None
                    else f"Point attribute {pin_name} of {obj.name}"
                )
                if identifier not in names_seen:
                    items.append((identifier, name, description))
                    names_seen.add(identifier)
    if not items:
        items.append(("NONE", "None", "No vertex groups found"))
    return items


def pin_is_plain(group, pin_item) -> bool:
    """Whether `pin_item` holds its vertices exactly and has nothing else to
    tell the decoder: no duration, no pull, no operation, no surface it
    follows and no allowance.

    Such a pin emits no settings, and a vertex with none is one the decoder
    holds exactly, so the encoder has to take its vertices out of what the
    pins listed before it emitted for the later pin to win them. A SOLID pin
    is never plain: it always carries the threshold its hard and soft parts
    are split at.
    """
    return (
        group.object_type != "SOLID"
        and not pin_item.use_pin_duration
        and not pin_item.use_pull
        and len(pin_item.operations) == 0
        and not getattr(pin_item, "follow_name", "")
        and not getattr(pin_item, "allow_intersection", False)
    )


def encode_vertex_group_identifier(obj_name: str, vg_name: str) -> str:
    """Canonical `[obj][vg]` identifier builder.

    All producers should go through this so the decoder's regex stays
    the single source of truth for the format.
    """
    return f"[{obj_name}][{vg_name}]"


@functools.lru_cache(maxsize=16384)
def decode_vertex_group_identifier(identifier: str):
    """Decode identifier in the format [NAME1][NAME2] to (NAME1, NAME2), allowing [ or ] in names."""
    # Kept: every draw and every pin tool reads the identifier of every pin.
    match = re.fullmatch(r"\[(.*)]\[(.*)]", identifier)
    if match:
        return match.group(1), match.group(2)
    return None, None


def pin_index_of(group, obj, obj_uuid: str, vg_name: str) -> int:
    """Index of *group*'s pin on the vertex group *vg_name* of *obj*, whose
    UUID is *obj_uuid*, or -1. *obj* is None for a deleted object."""
    pins = group.pin_vertex_groups
    if obj is not None:
        # Blender's own search by name finds a pin whose name is up to date.
        from ..core.uuid_registry import pin_names_current

        name = encode_vertex_group_identifier(obj.name, vg_name)
        at = pins.find(name)
        if (at >= 0 and pins[at].object_uuid == obj_uuid
                and decode_vertex_group_identifier(name)[1] == vg_name):
            return at
        # A pin that is not there, as one about to be added, is not searched
        # for one row at a time where the names are known to be up to date.
        if at < 0 and pin_names_current(group.uuid):
            return -1
    for index, item in enumerate(pins):
        if (item.object_uuid == obj_uuid
                and decode_vertex_group_identifier(item.name)[1] == vg_name):
            return index
    return -1


def assigned_index_of(group, obj, obj_uuid: str) -> int:
    """Index of *obj*, whose UUID is *obj_uuid*, among *group*'s objects, or -1."""
    rows = group.assigned_objects
    at = rows.find(obj.name)
    if at >= 0 and rows[at].uuid == obj_uuid:
        return at
    for index, item in enumerate(rows):
        if item.uuid == obj_uuid:
            return index
    return -1


def _split_pin_identifier(identifier: str):
    """``(object, vertex_group)`` an identifier names, or None when it names none."""
    if identifier.startswith("["):
        # The bracket form first: an object named "a::b" is in it unambiguous,
        # which the scripting API's proxies pass.
        obj_name, vg_name = decode_vertex_group_identifier(identifier)
        if obj_name is not None:
            return obj_name, vg_name
    if "::" in identifier:
        obj_name, vg_name = identifier.split("::", 1)
        return obj_name, vg_name
    return None


def parse_pin_identifier(
    identifier: str, error_cls,
) -> tuple[str, str]:
    """Parse a pin identifier in either `object::vgroup` or `[object][vgroup]` form.

    Raises `error_cls` on malformed input. Callers plug in their layer's
    exception type (MCPError, ValidationError, ...).
    """
    pair = _split_pin_identifier(identifier)
    if pair is not None:
        return pair
    if identifier.startswith("["):
        raise error_cls(
            "Invalid identifier format. Use 'object_name::vertex_group_name', or "
            "'[object_name][vertex_group_name]' when a name holds '::'"
        )
    raise error_cls(
        "vertex_group_identifier must be in format 'object_name::vertex_group_name', "
        "or '[object_name][vertex_group_name]' when a name holds '::'"
    )


def pin_identifier(obj_name: str, vg_name: str) -> str:
    """The identifier a client passes back to address the pin (object, vertex group).

    ``object::vgroup`` where that reads back as the same pair, which it does
    unless a name holds ``::`` (``a::b`` + ``c`` and ``a`` + ``b::c`` are both
    ``a::b::c``); then the bracket form ``[object][vgroup]``, which
    ``parse_pin_identifier`` reads first and which keeps ``::`` in a name.
    A reply that reports an identifier is therefore one the tools accept for
    the pin it names, whatever the object and the vertex group are called.
    """
    plain = f"{obj_name}::{vg_name}"
    if _split_pin_identifier(plain) == (obj_name, vg_name):
        return plain
    return encode_vertex_group_identifier(obj_name, vg_name)


def iterate_object_groups(scene):
    """Iterate over all object groups in the scene."""
    for i in range(N_MAX_GROUPS):
        prop_name = f"object_group_{i}"
        group = getattr(get_addon_data(scene), prop_name, None)
        if group:
            yield group


def iterate_active_object_groups(scene):
    """Iterate over active object groups in the scene."""
    for group in iterate_object_groups(scene):
        if group.active:
            yield group


class _MemberIndex:
    """What the open ``member_index`` blocks share: empty outside them."""

    def __init__(self):
        self.depth = 0  # nested blocks open
        self.rows: dict = {}  # scene uid -> {object UUID: its rows}
        self.memo: dict = {}  # what ``member_memo`` built


_members = _MemberIndex()


@contextlib.contextmanager
def member_index():
    """Answer ``member_rows`` from one walk of the groups, and
    ``get_object_by_uuid`` from one of the file, while the body runs.

    A tool that asks for the group of every piece, or of both ends of every
    seam, else walks every member of every group each time. Only for code that
    changes no group, no membership, no object and no mesh, and never held over
    a ``yield``.
    """
    from ..core.uuid_registry import object_index

    _members.depth += 1
    try:
        with object_index():
            yield
    finally:
        _members.depth -= 1
        if not _members.depth:
            _members.rows.clear()
            _members.memo.clear()


def member_memo(key, build):
    """``build()``, built once per *key* while a ``member_index`` block is open,
    and every time outside one."""
    if not _members.depth:
        return build()
    if key not in _members.memo:
        _members.memo[key] = build()
    return _members.memo[key]


def member_rows(scene, uid):
    """``(group, row)`` for each row of an active group of *scene* that names the
    object with UUID *uid*, in the order of the groups. None for no UUID."""
    if not uid:
        return ()
    if not _members.depth:
        return ((group, row) for group in iterate_active_object_groups(scene)
                for row in group.assigned_objects if row.uuid == uid)
    found = _members.rows.get(scene.session_uid)
    if found is None:
        found = _members.rows[scene.session_uid] = {}
        for group in iterate_active_object_groups(scene):
            for row in group.assigned_objects:
                found.setdefault(row.uuid, []).append((group, row))
    return found.get(uid, ())


def member_row(scene, uid):
    """The first of :func:`member_rows`, ``(None, None)`` without one."""
    return next(iter(member_rows(scene, uid)), (None, None))


# Object types that participate in the dynamics solve (STATIC is excluded).
DYNAMIC_OBJECT_TYPES = ("SOLID", "SHELL", "ROD", "PDRD", "SAND")


# The Preconditioner picker's identifiers (``State.precond``) and the name the
# solver takes for each. The encoder ships the value from this table and the
# MCP tool accepts its keys, so the picker, the tool and the solver cannot
# name different sets.
PRECOND_SOLVER_NAMES = {
    "BLOCK_JACOBI": "block-jacobi",
    "SCHWARZ": "schwarz",
    "MULTIGRID": "multigrid",
}


def multigrid_refusal(scene, state):
    """Why *scene* cannot be transferred with the Multigrid preconditioner, or None.

    The solver does not offer the multigrid beside a rigid body and stops
    such a run when it starts, after the transfer and the build. A scene
    that would meet that is refused at encode with this sentence instead,
    and the panel labels the picker whenever this answers, so both ask one
    predicate. A PDRD group with no included object sends the solver no
    body and is not counted.
    """
    if state.precond != "MULTIGRID":
        return None
    rigid = [
        group.name
        for group in iterate_active_object_groups(scene)
        if group.object_type == "PDRD"
        and any(assigned.included for assigned in group.assigned_objects)
    ]
    if not rigid:
        return None
    names = ", ".join(f"'{name}'" for name in rigid)
    return (
        iface_(
            "The Multigrid preconditioner does not solve PDRD groups, and this "
            "scene has {names}. Choose Block Jacobi or Schwarz as the "
            "Preconditioner under Linear System Solver, or delete the PDRD group "
            "or uncheck Include on its objects."
        ).format(names=names)
    )


def static_pin_refusal(group):
    """Why *group* takes no pin, or None when it takes pins.

    A STATIC collider's panel draws Transform ops in place of pins and the
    encoder sends it no pin, so a pin there would hold nothing.
    """
    if group.object_type != "STATIC":
        return None
    return iface_(
        "A STATIC group takes no pins: the solver is sent none for a collider. "
        "Move it with its Transform ops (add_static_op) or its own animation."
    )


def new_pin_refusal(group, obj):
    """Why *group* takes no pin on *obj*, or None when it does.

    The panel offers pins of the group's own objects only, and the encoder
    sends the pins of those alone, so a pin on any other object would hold
    nothing. *obj* is None for a name nothing answers to, which the caller
    reports itself.
    """
    refusal = static_pin_refusal(group)
    if refusal is not None or obj is None:
        return refusal
    from ..core.uuid_registry import get_object_uuid

    uid = get_object_uuid(obj)
    if uid and assigned_index_of(group, obj, uid) >= 0:
        return None
    return iface_(
        "'{name}' is not in this group, so a pin on it would hold nothing; "
        "add the object to the group first."
    ).format(name=obj.name)


# What a pin of a rigid (PDRD) group can be given: Pins & Motion draws these and
# leaves out the cloth controls, so the MCP tools, the Python API and the
# capture buttons refuse the rest through ``rigid_pin_refusal``.
RIGID_PIN_OP_TYPES = ("MOVE_BY", "SPIN")
RIGID_PIN_SPIN_CENTERS = ("CENTROID", "VERTEX")


def rigid_pin_refusal(group, what: str):
    """Why a pin of *group* cannot take *what*, or None when it can."""
    if group.object_type != "PDRD":
        return None
    return iface_(
        "A pin of a PDRD group takes no {what}: the body moves as one rigid "
        "transform, and its Pins & Motion section offers Release, Allow "
        "Intersections Here, and Translate and Rotate steps about the "
        "Centroid or a Vertex."
    ).format(what=what)


def unsent_spin_refusal(group):
    """Why *group* takes no angular velocity, or None when it takes one."""
    if group.object_type not in ("ROD", "SAND"):
        return None
    return iface_(
        "A {object_type} group takes no angular velocity: the solver "
        "receives a spin for SOLID, SHELL and PDRD objects only."
    ).format(object_type=group.object_type)


def has_simulatable_dynamics(scene) -> bool:
    """Return True if any active group holds a dynamic object with assignments."""
    return any(
        group.object_type in DYNAMIC_OBJECT_TYPES
        and len(group.assigned_objects) > 0
        for group in iterate_active_object_groups(scene)
    )


def group_data_path(group) -> str:
    """The data path of *group* from its scene, ``zozo_contact_solver.object_group_N``:
    what ``group.path_from_id()`` answers, found from the slot.

    Blender's ``path_from_id`` searches every collection of the add-on's state
    for the group, so it took 200 ms with 3000 objects assigned, on every
    group reset. The slots are thirty-two.
    """
    root = get_addon_data(group.id_data)
    pointer = group.as_pointer()
    for slot in range(N_MAX_GROUPS):
        held = getattr(root, f"object_group_{slot}", None)
        if held is not None and held.as_pointer() == pointer:
            return f"{_ADDON_NAMESPACE}.object_group_{slot}"
    raise ValueError(f"group '{group.name}' holds no slot of its scene")


def state_data_path() -> str:
    """The data path of the add-on's scene state: what
    ``get_addon_data(scene).state.path_from_id()`` answers, without the search
    of every collection that call makes."""
    return f"{_ADDON_NAMESPACE}.state"


def owner_data_path(owner, name: str) -> str:
    """The data path of the property *name* of *owner*, a group or the add-on's
    scene state, from its scene.

    Keys are written with it through the scene. Asked of the owner itself,
    Blender searches every collection of the add-on's state for the path on
    each call: 25 ms a search with 2000 objects assigned, and an insert makes
    two.
    """
    if owner.as_pointer() == get_addon_data(owner.id_data).state.as_pointer():
        return f"{state_data_path()}.{name}"
    return f"{group_data_path(owner)}.{name}"


def get_group_by_uuid(scene, group_uuid: str):
    """Get a group by its UUID."""
    for group in iterate_object_groups(scene):
        if group.uuid == group_uuid:
            return group
    return None


def get_active_group_by_uuid(scene, group_uuid: str):
    """Get an active group by its UUID."""
    group = get_group_by_uuid(scene, group_uuid)
    if group and group.active:
        return group
    return None



def get_group_slot_index(scene, group_uuid: str):
    """Return the ``object_group_N`` slot index holding *group_uuid*, else None.

    This is the index ``object.delete_group`` and the group panels address,
    resolved through ``object_group_{index}``. It is not ``ObjectGroup.index``,
    which numbers the active groups consecutively for display: the two agree
    only while every slot below the group is active, so a scene that has ever
    deleted a group can have them disagree.
    """
    for slot, group in enumerate(iterate_object_groups(scene)):
        if group.uuid == group_uuid:
            return slot
    return None


def find_available_group_slot(scene):
    """Find the first available object_group_N slot."""
    for i in range(N_MAX_GROUPS):
        prop_name = f"object_group_{i}"
        group = getattr(get_addon_data(scene), prop_name, None)
        if not group or not group.active:
            return i
    return None


def pair_supports_cross_stitch(type_a, type_b):
    """Check whether the given pair of group types supports cross-stitch.

    A STATIC collider may be a stitch TARGET for any dynamic source type
    (SOLID/SHELL/ROD). The STATIC side is treated like a SHELL target: its
    surface is a plain triangle mesh whose vertex indices map 1:1 to the
    solver (a STATIC is never re-tetrahedralized), so it needs no
    re-projection. A non-moving STATIC that participates in a stitch is
    promoted into the dynamic pinned namespace at decode time so the stitch
    index can reach it (see frontend ``_populate_static``).
    """
    pair = {type_a, type_b}
    return (
        pair == {"SHELL"}
        or pair == {"SOLID"}
        or pair == {"SHELL", "SOLID"}
        or pair == {"ROD", "SHELL"}
        or pair == {"ROD", "SOLID"}
        or pair == {"ROD"}
        or pair == {"SOLID", "STATIC"}
        or pair == {"SHELL", "STATIC"}
        or pair == {"ROD", "STATIC"}
    )


def pair_supports_weld(type_a, type_b):
    """Whether a pair of these two group types can be welded. A weld shares
    the seam's vertices, and only a shell simulates the vertices it is drawn
    with on both sides of a bend."""
    return {type_a, type_b} == {"SHELL"}


def unstitchable_pair_refusal(type_a, type_b):
    """Why objects of these two group types cannot form a stitch, or None."""
    if pair_supports_cross_stitch(type_a, type_b):
        return None
    return iface_("a {type_a} object and a {type_b} object cannot be stitched").format(type_a=type_a, type_b=type_b)


def assign_display_indices(scene):
    """Assign display indices to active groups sequentially."""
    active_groups = list(iterate_active_object_groups(scene))
    for idx, group in enumerate(active_groups):
        group.index = idx
