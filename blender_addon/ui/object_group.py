# File: object_group.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import sys
import uuid

import bpy  # pyright: ignore
from bpy.props import (  # pyright: ignore
    BoolProperty,
    CollectionProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import PropertyGroup  # pyright: ignore
from ..i18n.text import iface_, tip_

from ..models.enum_props import EnumProperty, dynamic_enum_items, kept_by_name
from .profile_selection import gate as profile_gate
from ..models.groups import OBJECT_GROUP_DEFAULTS, get_object_type, get_vertex_group_items
from ..models.material_locks import LOCKABLE_MATERIAL_PROPS, lock_name, unlocked_values
from .state_types import (
    NOT_ANIMATABLE,
    AssignedObject,
    IntersectionAllowanceObject,
    MaterialMapItem,
    PinVertexGroupItem,
    display_name_property,
)


# The contact and bending values a group takes when its Type becomes Rod.
_ROD_SWITCH_VALUES = {"contact_gap": 0.001, "contact_offset": 0.005, "bend": 1.0}


def _build_assigned_object_enum_items(group) -> list:
    """Build EnumProperty items for the included assigned objects of a group.

    Returns a list of ``(uuid, label, "")`` tuples (label is the live object
    name when resolvable, else the stored name or a uuid prefix), with a single
    ``NONE`` fallback when no objects are assigned. The object-selection
    callbacks share this body; each is wrapped with @dynamic_enum_items so the
    returned strings outlive the callback return.
    """
    from ..core.uuid_registry import get_object_by_uuid, index_memo, object_index

    def build():
        items = []
        for assigned in group.assigned_objects:
            if assigned.included and assigned.uuid:
                obj = get_object_by_uuid(assigned.uuid)
                label = obj.name if obj else (assigned.name or assigned.uuid[:8])
                items.append((assigned.uuid, label, ""))
        if not items:
            items.append(("NONE", iface_("None"), tip_("No objects assigned")))
        return items

    with object_index():
        return index_memo(("assigned_items", group.as_pointer()), build)


def _invalidate_overlay_from_group(self=None, ctx=None):
    """Bump overlay version so velocity/group-scoped batches rebuild.

    Signature matches Blender PropertyGroup `update=` callbacks, so the
    function can be passed directly without a wrapper lambda.
    """
    from ..models.groups import invalidate_overlays
    invalidate_overlays()


@dynamic_enum_items
def _get_material_profile_items(self, context):
    """Dynamic callback for material_profile_selection EnumProperty."""
    from .dynamics.profile_ops import profile_enum_items

    return profile_enum_items(self.material_profile_path, tip_("Material profile: {name}"))


def _on_material_profile_selected(self, context):
    """Update callback when user picks a material param profile: apply the
    entry the dropdown's gate accepted (ui/profile_selection.py). A refused
    or NONE choice leaves nothing to apply."""
    from ..core.profile import apply_material_profile
    from ..core.utils import redraw_all_areas
    from .profile_selection import take_accepted

    profile = take_accepted(self, "material_profile_selection")
    if profile is None:
        redraw_all_areas(context)
        return
    apply_material_profile(profile, self)
    from ..models.groups import invalidate_overlays
    invalidate_overlays()
    redraw_all_areas(context)


@dynamic_enum_items
def _get_material_preset_items(self, context):
    """Dynamic callback for the material_preset_selection EnumProperty.

    Lists only presets whose ``object_type`` matches the group's current Type,
    so a SHELL group sees only fabric presets and a SOLID group only soft-solid
    presets; a PDRD group has no presets, so its list is just the NONE entry
    (decision D2).
    """
    from ..core.material_presets import get_preset_items, is_untouched, preset_of

    return get_preset_items(
        self.object_type, custom=not preset_of(self) and not is_untouched(self))


def _get_material_preset(self):
    """The preset whose values the group has, so the dropdown names the fabric
    chosen and reads "Custom" once a value differs."""
    from ..core.material_presets import preset_of

    name = preset_of(self)
    names = [item[0] for item in _get_material_preset_items(self, bpy.context)]
    return names.index(name) if name else 0


def _set_material_preset(self, value):
    """Apply the preset picked. A preset whose apply raises has written part
    of itself: the panel is redrawn on that way out too, and the error goes on."""
    from ..core.material_presets import apply_material_preset
    from ..core.utils import redraw_all_areas
    from ..models.groups import invalidate_overlays

    name = _get_material_preset_items(self, bpy.context)[value][0]
    if name == "NONE":
        return
    try:
        apply_material_preset(name, self)
    finally:
        invalidate_overlays()
        redraw_all_areas(bpy.context)


@dynamic_enum_items
def _get_pin_profile_items(self, context):
    """Dynamic callback for pin_profile_selection EnumProperty."""
    from .dynamics.profile_ops import profile_enum_items

    return profile_enum_items(self.pin_profile_path, tip_("Pin profile: {name}"))


def _on_pin_profile_selected(self, context):
    """Update callback when user picks a pin profile.

    Pin profile files store per-pin operation sets (saved by
    ``SavePinProfile``), NOT the bulk ``{pins: ...}`` format. The entry the
    dropdown's gate accepted (ui/profile_selection.py) is applied to the
    currently selected pin item via ``apply_pin_operations``, matching
    ``ReloadPinProfile``; the gate refuses a choice with no pin selected and
    operations a keyframed or captured pin cannot take.
    """
    from ..core.profile import apply_pin_operations
    from ..core.utils import redraw_all_areas
    from ..models.groups import invalidate_overlays
    from .profile_selection import take_accepted

    profile = take_accepted(self, "pin_profile_selection")
    if profile is None:
        redraw_all_areas(context)
        return
    apply_pin_operations(profile, self.pin_vertex_groups[self.pin_vertex_groups_index])
    invalidate_overlays()
    redraw_all_areas(context)


def _fluid_sim(self):
    from ..models.fluid_sims import influence_name
    return influence_name(self)


def _set_fluid_sim(self, value):
    from ..models.fluid_sims import set_influence
    set_influence(self, value)


class ObjectGroup(PropertyGroup):
    # Empty is the unnamed group, drawn as "Group N".
    # [node] group.name
    # [feature] prop:ObjectGroup.name
    name: display_name_property(  # pyright: ignore
        "The group name", allow_empty=True,
        description="Group name", options=NOT_ANIMATABLE,
    )
    # [node] action.load_profile
    # [feature] prop:ObjectGroup.material_profile_path
    material_profile_path: StringProperty(
        name="Material Profile",
        subtype="FILE_PATH",
        default=OBJECT_GROUP_DEFAULTS["material_profile_path"],
        description="Path to a TOML material parameter profile file",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] action.load_profile
    # [feature] prop:ObjectGroup.material_profile_selection
    material_profile_selection: EnumProperty(
        name="Material Profile",
        **kept_by_name("material_profile_selection", _get_material_profile_items,
                       gate=profile_gate("material_profile_selection")),
        update=_on_material_profile_selected,
        description="Select a material parameter profile",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Credit: Material presets were requested by logan683 (GitHub issue #71)
    # and KFIflex (GitHub discussion #87).
    # [node] material_preset.preset
    # [feature] prop:ObjectGroup.material_preset_selection
    material_preset_selection: EnumProperty(
        name="Material Preset",
        items=_get_material_preset_items,
        get=_get_material_preset,
        set=_set_material_preset,
        description="Apply a bundled, physically-grounded material preset "
        "(filtered by this group's Type; applying it never changes the Type)",
        options={"SKIP_SAVE"},
    )  # pyright: ignore
    # [node] action.load_profile
    # [feature] prop:ObjectGroup.pin_profile_path
    pin_profile_path: StringProperty(
        name="Pin Profile",
        subtype="FILE_PATH",
        default=OBJECT_GROUP_DEFAULTS["pin_profile_path"],
        description="Path to a TOML pin configuration profile file",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] action.load_profile
    # [feature] prop:ObjectGroup.pin_profile_selection
    pin_profile_selection: EnumProperty(
        name="Pin Profile",
        **kept_by_name("pin_profile_selection", _get_pin_profile_items,
                       gate=profile_gate("pin_profile_selection")),
        update=_on_pin_profile_selected,
        description="Select a pin configuration profile",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] group.objects
    # [feature] prop:ObjectGroup.assigned_objects
    assigned_objects: CollectionProperty(type=AssignedObject, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:ObjectGroup.assigned_objects_index
    assigned_objects_index: IntProperty(
        name="Selected Object",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore  # Selected item in assigned objects list
    # [feature] prop:ObjectGroup.index
    index: IntProperty(default=-1, options=NOT_ANIMATABLE)  # pyright: ignore  # Display index for UI
    # [feature] prop:ObjectGroup.uuid
    uuid: StringProperty(default="", options=NOT_ANIMATABLE)  # pyright: ignore  # Unique identifier
    # [node] group.pins
    # [feature] prop:ObjectGroup.pin_vertex_groups
    pin_vertex_groups: CollectionProperty(type=PinVertexGroupItem, options=NOT_ANIMATABLE)  # pyright: ignore
    # Spatial material maps: each varies one parameter across the surface from
    # this group's own slider toward a target, weighted per vertex. Empty for a
    # group whose materials are uniform, which is every group by default.
    # [node] material
    # [feature] prop:ObjectGroup.material_maps
    material_maps: CollectionProperty(type=MaterialMapItem, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:ObjectGroup.material_maps_index
    material_maps_index: IntProperty(
        name="Selected Material Map",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options={"HIDDEN"},
    )  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:ObjectGroup.pin_vertex_groups_index
    pin_vertex_groups_index: IntProperty(
        name="Selected Pin",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore

    @dynamic_enum_items
    def _get_velocity_object_items(self, context):
        return _build_assigned_object_enum_items(self)

    # [node] none: which object the panel shows
    # [feature] prop:ObjectGroup.velocity_object_selection
    velocity_object_selection: EnumProperty(
        name="Object",
        **kept_by_name("velocity_object_selection", _get_velocity_object_items),
        description="Select object for velocity keyframes",
        options={"SKIP_SAVE"},
    )  # pyright: ignore
    # [node] action.set_viewport_preview
    # [feature] prop:ObjectGroup.preview_velocity
    preview_velocity: BoolProperty(
        name="Preview Direction",
        default=OBJECT_GROUP_DEFAULTS["preview_velocity"],
        description="Show velocity directions in viewport for all objects in this group",
        update=_invalidate_overlay_from_group,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # [node] group.collision_windows
    # [feature] prop:ObjectGroup.use_collision_windows
    use_collision_windows: BoolProperty(
        name="Collision Active Duration Windows",
        default=OBJECT_GROUP_DEFAULTS["use_collision_windows"],
        description="Restrict collision detection to specific time windows per object",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    @dynamic_enum_items
    def _get_collision_window_object_items(self, context):
        return _build_assigned_object_enum_items(self)

    # [node] none: which object the panel shows
    # [feature] prop:ObjectGroup.collision_window_object_selection
    collision_window_object_selection: EnumProperty(
        name="Object",
        **kept_by_name("collision_window_object_selection", _get_collision_window_object_items),
        description="Select object for collision window editing",
        options={"SKIP_SAVE"},
    )  # pyright: ignore

    @dynamic_enum_items
    def _get_tet_object_items(self, context):
        return _build_assigned_object_enum_items(self)

    # [node] none: which object the panel shows
    # [feature] prop:ObjectGroup.tet_object_selection
    tet_object_selection: EnumProperty(
        name="Object",
        **kept_by_name("tet_object_selection", _get_tet_object_items),
        description="Select object whose tetrahedralizer settings to edit",
        options={"SKIP_SAVE"},
    )  # pyright: ignore

    def ensure_uuid(self):
        """Ensure this group has a UUID assigned."""
        if not self.uuid:
            self.uuid = str(uuid.uuid4())
        return self.uuid

    def reset_to_defaults(self):
        """Reset all parameters to their PropertyGroup defaults.

        This method uses the centralized OBJECT_GROUP_DEFAULTS dictionary
        to ensure single source of truth for all default values. The overlays
        the writes ask for are applied once, at the end.
        """
        from .dynamics.overlay import batched_overlays

        with batched_overlays():
            # The material sliders' keyframes are addressed by slot, not by group,
            # so they go with the group: a curve left behind would animate the next
            # group made in this slot.
            from ..core.utils import remove_id_curves
            from ..models.groups import group_data_path
            remove_id_curves(self.id_data, group_data_path(self) + ".")

            # Reset all properties using the centralized defaults
            for property_name, default_value in OBJECT_GROUP_DEFAULTS.items():
                if hasattr(self, property_name):
                    # A default Blender refuses raises: a group slot recycled with
                    # a leftover parameter would carry it into the next group.
                    setattr(self, property_name, default_value)

            # Set color based on default object type
            self.color = get_object_type(OBJECT_GROUP_DEFAULTS["object_type"])

            # Clear collections, identity and guard flags. A group SLOT is recycled
            # by `create_group`, so anything left behind reappears on the next group
            # made in that slot: a collection naming vertex groups that belong to
            # some other object, a uuid that makes a retired handle resolve to an
            # unrelated live group, or a padlock that silently drops its parameter
            # from the next preset applied.
            #
            # Every assigned object's membership ends here, and a merge pair ends
            # with its object's membership, so the pairs naming them go too.
            from .dynamics.utils import cleanup_merge_pairs_for_objects
            cleanup_merge_pairs_for_objects(
                self.id_data,
                {assigned.uuid for assigned in self.assigned_objects if assigned.uuid},
            )
            self.assigned_objects.clear()
            self.pin_vertex_groups.clear()
            self.material_maps.clear()
            self.material_maps_index = 0
            # Every allowance subset names objects by uuid, so a slot recycled by
            # `create_group` would otherwise start life narrowing a brand new
            # allowance to objects of whichever group last held this slot.
            self.allow_self_intersection_objects.clear()
            self.allow_self_intersection_objects_index = -1
            self.allow_inter_object_intersection_objects.clear()
            self.allow_inter_object_intersection_objects_index = -1
            self.allow_inter_group_intersection_objects.clear()
            self.allow_inter_group_intersection_objects_index = -1
            self.allow_existing_intersection_objects.clear()
            self.allow_existing_intersection_objects_index = -1
            # A force field source narrowed to this group names it by uuid, so the
            # reference goes with the group rather than outliving it.
            from ..models.force_field_targets import drop_group
            drop_group(self.id_data, self.uuid)
            self.uuid = ""
            from ..models.material_locks import LOCKABLE_MATERIAL_PROPS, lock_name
            for locked_prop in LOCKABLE_MATERIAL_PROPS:
                try:
                    setattr(self, lock_name(locked_prop), False)
                except AttributeError:
                    # A lock whose property this type does not carry.
                    continue

    def update_object_type(self, _):
        self.color = get_object_type(self.object_type)
        # Ensure rod_model is always ARAP for ROD objects
        if self.object_type == "ROD":
            self.rod_model = "ARAP"
            self.use_group_bounding_box_diagonal = False
            # The rod values are written like a preset's: a padlocked value
            # keeps what the artist set.
            for prop, value in unlocked_values(_ROD_SWITCH_VALUES, self).items():
                setattr(self, prop, value)
        from .dynamics.overlay import apply_object_overlays
        apply_object_overlays()

    def update_overlay_color(self, _):
        """Update object colors when overlay color setting changes"""
        # Import here to avoid circular imports
        from .dynamics.overlay import apply_object_overlays

        apply_object_overlays()

    def _invalidate_overlay(self, context):
        from .dynamics.overlay import apply_object_overlays
        apply_object_overlays()

    # [node] group.object_type, material.object_type
    # [feature] prop:ObjectGroup.object_type
    object_type: EnumProperty(  # pyright: ignore
        name="Type",
        items=[
            ("SOLID", "Solid", "Solid object"),
            ("SHELL", "Shell", "Shell object"),
            ("ROD", "Rod", "Rod object"),
            ("STATIC", "Static", "Static object"),
            ("PDRD", "PDRD", "Painless Differentiable Rotation Dynamics: exactly-rigid body whose surface mesh moves as a single best-fit rigid transform (no tetrahedralization)"),
            ("SAND", "Sand", "Granular / sand body"),
        ],
        default=OBJECT_GROUP_DEFAULTS["object_type"],
        update=update_object_type,
        options=NOT_ANIMATABLE,
    )
    # [node] group.color, group.alpha
    # [feature] prop:ObjectGroup.color
    color: FloatVectorProperty(  # pyright: ignore
        name="Color",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=get_object_type("SOLID"),
        description="Color for the group",
        update=update_overlay_color,
        options=NOT_ANIMATABLE,
    )
    # [node] material.solid_model
    # [feature] prop:ObjectGroup.solid_model
    solid_model: EnumProperty(  # pyright: ignore
        name="Model",
        items=[
            ("STABLE_NEOHOOKEAN", "Stable NeoHookean", "Stable NeoHookean model"),
            ("ARAP", "ARAP", "As-Rigid-As-Possible model"),
        ],
        default=OBJECT_GROUP_DEFAULTS["solid_model"],
        options=NOT_ANIMATABLE,
    )
    # [node] material.shell_model
    # [feature] prop:ObjectGroup.shell_model
    shell_model: EnumProperty(  # pyright: ignore
        name="Model",
        # Blender stores ``EnumProperty`` values as the integer ``number``
        # field. Explicit numbers below freeze each identifier to its slot
        # so older ``.blend`` files keep loading as the same identifier
        # even though ``STABLE_NEOHOOKEAN`` is no longer a valid choice
        # for shell groups. The empty visible name suppresses the entry
        # from the dropdown, and the encoder refuses a SHELL group still
        # holding it (``models.groups.withdrawn_shell_model_refusal``), so
        # slot 0 stays reserved for it and is never given to another item.
        items=[
            ("STABLE_NEOHOOKEAN", "", "", "NONE", 0),
            ("ARAP", "ARAP", "As-Rigid-As-Possible model", "NONE", 1),
            ("BARAFF_WITKIN", "Baraff-Witkin", "Baraff-Witkin model", "NONE", 2),
        ],
        default=OBJECT_GROUP_DEFAULTS["shell_model"],
        options=NOT_ANIMATABLE,
    )
    # [node] material.rod_model
    # [feature] prop:ObjectGroup.rod_model
    rod_model: EnumProperty(  # pyright: ignore
        name="Model",
        items=[
            ("ARAP", "ARAP", "As-Rigid-As-Possible model"),
        ],
        default=OBJECT_GROUP_DEFAULTS["rod_model"],
        options=NOT_ANIMATABLE,
    )
    # [node] material.rod_density
    # [feature] prop:ObjectGroup.rod_density
    rod_density: FloatProperty(
        name="Density (kg/m)",
        default=OBJECT_GROUP_DEFAULTS["rod_density"],
        min=1.0e-6,  # a single hair is 6.5e-6
        max=10000,
        precision=6,
        description="Linear density of the rod material",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.shell_density
    # [feature] prop:ObjectGroup.shell_density
    shell_density: FloatProperty(
        name="Density (kg/m\u00b2)",
        default=OBJECT_GROUP_DEFAULTS["shell_density"],
        min=0.01,
        max=10000,
        precision=2,
        description="Area density of the shell material",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.solid_density
    # [feature] prop:ObjectGroup.solid_density
    solid_density: FloatProperty(
        name="Density (kg/m\u00b3)",
        default=OBJECT_GROUP_DEFAULTS["solid_density"],
        min=0.01,
        max=10000,
        precision=2,
        description="Volume density of the solid material",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.pdrd_density
    # [feature] prop:ObjectGroup.pdrd_density
    pdrd_density: FloatProperty(
        name="Density (kg/m³)",
        default=OBJECT_GROUP_DEFAULTS["pdrd_density"],
        min=0.01,
        max=10000,
        precision=2,
        description="Volume density of the PDRD body; mass is the density times the enclosed volume of the surface mesh",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Credit: Bouncy rigid bodies were requested by 11334464 (GitHub issue
    # #161).
    # [node] material.pdrd_restitution
    # [feature] prop:ObjectGroup.pdrd_restitution
    pdrd_restitution: FloatProperty(
        name="Restitution",
        default=OBJECT_GROUP_DEFAULTS["pdrd_restitution"],
        min=0.0,
        max=1.0,
        precision=2,
        subtype="FACTOR",
        description=(
            "How much of its approach speed the body keeps when it bounces. 0 stops "
            "it dead on impact; 1 asks for a perfectly elastic bounce. Approximate: "
            "a bounce off another body may differ from one off an invisible wall, "
            "but a bounce never returns more energy than the body brought in. "
            "Keyframe it down to 0 to let a bouncing body come to rest"
        ),
    )  # pyright: ignore
    # [node] material.sand_grain_radius
    # [feature] prop:ObjectGroup.sand_grain_radius
    sand_grain_radius: FloatProperty(
        name="Grain Radius (m)",
        default=OBJECT_GROUP_DEFAULTS["sand_grain_radius"],
        min=1e-4,
        precision=4,
        description="Per-grain radius of the granular (sand) particles",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.sand_particle_mass
    # [feature] prop:ObjectGroup.sand_particle_mass
    sand_particle_mass: FloatProperty(
        name="Particle Mass (g)",
        default=OBJECT_GROUP_DEFAULTS["sand_particle_mass"],
        min=1e-6,
        max=1e6,
        precision=4,
        description="Mass of a single sand particle, in grams (sent to the solver in kilograms)",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.sand_friction
    # [feature] prop:ObjectGroup.sand_friction
    sand_friction: FloatProperty(
        name="Friction",
        default=OBJECT_GROUP_DEFAULTS["sand_friction"],
        min=0.0,
        precision=2,
        description="Inter-grain friction coefficient of the granular (sand) body",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Credit: a-gostynski reported the crash that motivated spring-held
    # colliders (GitHub issue #129).
    # [node] material.enable_soft_constraint
    # [feature] prop:ObjectGroup.enable_soft_constraint
    enable_soft_constraint: BoolProperty(
        name="Apply Soft Constraints",
        default=OBJECT_GROUP_DEFAULTS["enable_soft_constraint"],
        description="Hold this collider with springs instead of pinning it "
        "exactly, so contact can push it off its animated path",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Strictly positive: a pull weight of zero is what classifies a pin as a
    # hard fix, so a zero here would silently reinstate the exact constraint
    # this checkbox exists to remove. The encoder rejects it rather than
    # relying on this minimum, which the MCP and profile paths bypass.
    # [node] material.soft_constraint_stiffness
    # [feature] prop:ObjectGroup.soft_constraint_stiffness
    soft_constraint_stiffness: FloatProperty(
        name="Stiffness",
        default=OBJECT_GROUP_DEFAULTS["soft_constraint_stiffness"],
        min=1e-6,
        soft_min=0.001,
        soft_max=1000.0,
        precision=4,
        description="Spring stiffness holding each collider vertex to its "
        "animated position. Lower yields more to contact; raise it toward an "
        "exact pin",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    @dynamic_enum_items
    def _get_pdrd_hinge_object_items(self, context):
        return _build_assigned_object_enum_items(self)

    # [node] none: which object the panel shows
    # [feature] prop:ObjectGroup.pdrd_hinge_object_selection
    pdrd_hinge_object_selection: EnumProperty(
        name="Object",
        **kept_by_name("pdrd_hinge_object_selection", _get_pdrd_hinge_object_items),
        description="Select which PDRD body's hinge to edit",
        options={"SKIP_SAVE"},
    )  # pyright: ignore
    # [node] action.set_viewport_preview
    # [feature] prop:ObjectGroup.pdrd_hinge_visualize
    pdrd_hinge_visualize: BoolProperty(
        name="Visualize",
        default=OBJECT_GROUP_DEFAULTS["pdrd_hinge_visualize"],
        description="Draw the hinge axle gizmo in the viewport for hinged bodies in this group",
        update=_invalidate_overlay_from_group,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    @dynamic_enum_items
    def _get_lock_translation_object_items(self, context):
        return _build_assigned_object_enum_items(self)

    # [node] none: which object the panel shows
    # [feature] prop:ObjectGroup.lock_translation_object_selection
    lock_translation_object_selection: EnumProperty(
        name="Object",
        **kept_by_name("lock_translation_object_selection", _get_lock_translation_object_items),
        description="Select which object's Lock Translation / Lock Rotation to edit",
        options={"SKIP_SAVE"},
    )  # pyright: ignore
    # [node] action.set_viewport_preview
    # [feature] prop:ObjectGroup.preview_lock_translation
    preview_lock_translation: BoolProperty(
        name="Preview Axis",
        default=OBJECT_GROUP_DEFAULTS["preview_lock_translation"],
        description=(
            "Show Lock Translation and Lock Rotation axes in the viewport "
            "for enabled objects in this group"
        ),
        update=_invalidate_overlay_from_group,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    @dynamic_enum_items
    def _get_bend_ref_object_items(self, context):
        return _build_assigned_object_enum_items(self)

    # [node] none: which object the panel shows
    # [feature] prop:ObjectGroup.bend_ref_object_selection
    bend_ref_object_selection: EnumProperty(
        name="Object",
        **kept_by_name("bend_ref_object_selection", _get_bend_ref_object_items),
        description="Select which object's reference rest angle to edit",
        options={"SKIP_SAVE"},
    )  # pyright: ignore
    @dynamic_enum_items
    def _get_rest_shape_object_items(self, context):
        return _build_assigned_object_enum_items(self)

    # [node] none: which object the panel shows
    # [feature] prop:ObjectGroup.rest_shape_object_selection
    rest_shape_object_selection: EnumProperty(
        name="Object",
        **kept_by_name("rest_shape_object_selection", _get_rest_shape_object_items),
        description="Select which object's rest shape to edit",
        options={"SKIP_SAVE"},
    )  # pyright: ignore
    # [node] material.rod_young_modulus
    # [feature] prop:ObjectGroup.rod_young_modulus
    rod_young_modulus: FloatProperty(
        name="Young's Modulus (Pa/\u03c1)",
        default=OBJECT_GROUP_DEFAULTS["rod_young_modulus"],
        min=0.01,
        soft_max=10000000.0,
        max=1000000000.0,
        precision=2,
        description="Young's modulus for the rod material",
    )  # pyright: ignore
    # [node] material.shell_young_modulus
    # [feature] prop:ObjectGroup.shell_young_modulus
    shell_young_modulus: FloatProperty(
        name="Young's Modulus (Pa/\u03c1)",
        default=OBJECT_GROUP_DEFAULTS["shell_young_modulus"],
        min=0.01,
        soft_max=10000000.0,
        max=1000000000.0,
        precision=2,
        description="Young's modulus for the shell material",
    )  # pyright: ignore
    # [node] material.solid_young_modulus
    # [feature] prop:ObjectGroup.solid_young_modulus
    solid_young_modulus: FloatProperty(
        name="Young's Modulus (Pa/\u03c1)",
        default=OBJECT_GROUP_DEFAULTS["solid_young_modulus"],
        min=0.01,
        soft_max=10000000.0,
        max=1000000000.0,
        precision=2,
        description="Young's modulus for the solid material",
    )  # pyright: ignore
    # Credit: A Young's modulus in true pascals was requested by Geetaur
    # (GitHub discussion #53, issue #60).
    # [node] material.young_mod_density_normalized
    # [feature] prop:ObjectGroup.young_mod_density_normalized
    young_mod_density_normalized: BoolProperty(
        name="Density-Normalized (Pa/\u03c1)",
        default=OBJECT_GROUP_DEFAULTS["young_mod_density_normalized"],
        description=(
            "Sets what the Young's Modulus field above means. When enabled "
            "(default) it is a density-normalized value in Pa/\u03c1, the solver's "
            "native convention: changing a body's density alone leaves its "
            "motion unchanged. Keep it on to match existing scenes. Disable it "
            "to enter a true Young's modulus in pascals (for example a value "
            "from a material reference table); the addon then divides it by "
            "this group's density before sending it to the solver, so a denser "
            "body of the same material is correspondingly stiffer to move"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.shell_poisson_ratio
    # [feature] prop:ObjectGroup.shell_poisson_ratio
    shell_poisson_ratio: FloatProperty(
        name="Poisson's Ratio",
        default=OBJECT_GROUP_DEFAULTS["shell_poisson_ratio"],
        min=0.0,
        max=0.4999,
        precision=4,
        description="Poisson's ratio for the shell material",
    )  # pyright: ignore
    # [node] material.solid_poisson_ratio
    # [feature] prop:ObjectGroup.solid_poisson_ratio
    solid_poisson_ratio: FloatProperty(
        name="Poisson's Ratio",
        default=OBJECT_GROUP_DEFAULTS["solid_poisson_ratio"],
        min=0.0,
        max=0.4999,
        precision=4,
        description="Poisson's ratio for the solid material",
    )  # pyright: ignore
    # [node] material.friction
    # [feature] prop:ObjectGroup.friction
    friction: FloatProperty(
        name="Friction",
        default=OBJECT_GROUP_DEFAULTS["friction"],
        min=0.0,
        max=1.0,
        precision=2,
        description="Friction coefficient",
    )  # pyright: ignore
    # [node] material.contact_gap
    # [feature] prop:ObjectGroup.contact_gap
    contact_gap: FloatProperty(
        name="Contact Gap",
        default=OBJECT_GROUP_DEFAULTS["contact_gap"],
        min=0.001,
        max=0.01,
        precision=3,
        description="Contact gap (scaled by World Scaling before use)",
    )  # pyright: ignore
    # [node] material.use_group_bounding_box_diagonal
    # [feature] prop:ObjectGroup.use_group_bounding_box_diagonal
    use_group_bounding_box_diagonal: BoolProperty(
        name="Use Object Bounding Box Diagonal",
        default=OBJECT_GROUP_DEFAULTS["use_group_bounding_box_diagonal"],
        description=(
            "Size the contact gap and offset of each object from its own "
            "bounding box diagonal"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.contact_gap_rat
    # [feature] prop:ObjectGroup.contact_gap_rat
    contact_gap_rat: FloatProperty(
        name="Contact Gap Ratio",
        default=OBJECT_GROUP_DEFAULTS["contact_gap_rat"],
        min=1e-5,
        max=1.0,
        precision=5,
        description="Contact gap as ratio of each object's own bounding box diagonal",
    )  # pyright: ignore
    # Stored and displayed as a percentage, like `strain_limit_percent`. The
    # encoder converts to the wire fraction (value / 100) at the solver
    # boundary. Read once per transfer, so it offers no keyframe. The rule it
    # sets follows Gomez-Nogales et al., "Unlocking Thickness Modeling for
    # Codimensional Contact Simulation" (arXiv:2510.10256).
    # [node] material.contact_gap_limit_percent
    # [feature] prop:ObjectGroup.contact_gap_limit_percent
    contact_gap_limit_percent: FloatProperty(
        name="Local Gap Limit",
        default=OBJECT_GROUP_DEFAULTS["contact_gap_limit_percent"],
        min=1.0,
        max=50.0,
        precision=1,
        subtype="PERCENTAGE",
        description=(
            "Caps the contact gap at this percentage of the room between mesh "
            "neighbors: the smallest triangle height or rod segment length "
            "nearby, less twice the contact offset. A wider gap makes "
            "neighboring vertices push each other apart, which swells a fine "
            "mesh and stiffens it against bending"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.contact_offset
    # [feature] prop:ObjectGroup.contact_offset
    contact_offset: FloatProperty(
        name="Contact Offset",
        default=OBJECT_GROUP_DEFAULTS["contact_offset"],
        min=0.0,
        max=0.03,
        precision=3,
        description="Contact offset (scaled by World Scaling before use)",
    )  # pyright: ignore
    # [node] material.contact_offset_rat
    # [feature] prop:ObjectGroup.contact_offset_rat
    contact_offset_rat: FloatProperty(
        name="Contact Offset Ratio",
        default=OBJECT_GROUP_DEFAULTS["contact_offset_rat"],
        min=0.0,
        max=1.0,
        precision=5,
        description="Contact offset as ratio of each object's own bounding box diagonal",
    )  # pyright: ignore
    # [node] material.enable_strain_limit
    # [feature] prop:ObjectGroup.enable_strain_limit
    enable_strain_limit: BoolProperty(
        name="Enable Strain Limit",
        default=OBJECT_GROUP_DEFAULTS["enable_strain_limit"],
        description="Limit how far a shell or rod can stretch",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Stored and displayed as a percentage (1% allows 1% stretch). The encoder
    # converts to the wire fraction (value / 100) at the solver boundary. Named
    # distinctly from the old fractional `strain_limit` so pre-existing .blend
    # files fall back to the default here instead of reading a misscaled value.
    # [node] material.strain_limit_percent
    # [feature] prop:ObjectGroup.strain_limit_percent
    strain_limit_percent: FloatProperty(
        name="Strain Limit",
        default=OBJECT_GROUP_DEFAULTS["strain_limit_percent"],
        min=0.0,
        max=100.0,
        precision=2,
        subtype="PERCENTAGE",
        description="Maximum stretch beyond rest length, as a percentage "
        "(1% allows 1% stretch)",
    )  # pyright: ignore
    # [node] material.ease_in
    # [feature] prop:ObjectGroup.ease_in
    ease_in: BoolProperty(
        name="Ease In",
        default=OBJECT_GROUP_DEFAULTS["ease_in"],
        description=(
            "Let cloth start stretched past its Strain Limit and draw in to "
            "its flat pattern over the first frames"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.force_field_weight
    # [feature] prop:ObjectGroup.force_field_weight
    force_field_weight: FloatProperty(
        name="Force Field Weight",
        default=OBJECT_GROUP_DEFAULTS["force_field_weight"],
        min=0.0,
        soft_max=2.0,
        precision=3,
        description=(
            "Scale on the scene's force fields for this group's objects: 1 applies "
            "them as authored, 0 leaves the group unaffected"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # The fluid simulator that influences this group: its UUID, and its name
    # for the day it is gone. ``fluid_sim`` reads and writes both.
    # [node] material.fluid_sim
    # [feature] prop:ObjectGroup.fluid_sim_uuid
    fluid_sim_uuid: StringProperty(options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] material.fluid_sim
    # [feature] prop:ObjectGroup.fluid_sim_name
    fluid_sim_name: StringProperty(options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] material.fluid_sim
    # [feature] prop:ObjectGroup.fluid_sim
    fluid_sim: StringProperty(
        name="Fluid Simulator",
        description=(
            "The fluid simulator whose air pushes this group's objects and is pushed "
            "by them. Empty for none"
        ),
        get=_fluid_sim,
        set=_set_fluid_sim,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.strand_diameter
    # [feature] prop:ObjectGroup.strand_diameter
    strand_diameter: FloatProperty(
        name="Strand Diameter (m)",
        default=OBJECT_GROUP_DEFAULTS["strand_diameter"],
        min=1.0e-6,
        max=1.0,
        soft_max=0.05,
        step=0.001,
        precision=5,
        description=(
            "How thick one strand of the rod is, for the fluid simulator's drag. A rod "
            "heavier than one strand stands for as many as weigh the same and catches the "
            "wind of all of them. The default is a hair's: give a rope or a wire its own "
            "diameter. In meters, whatever the World Scaling"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.enable_inflate
    # [feature] prop:ObjectGroup.enable_inflate
    enable_inflate: BoolProperty(
        name="Inflate",
        default=OBJECT_GROUP_DEFAULTS["enable_inflate"],
        description="Enable inflation pressure for the shell surface",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.inflate_pressure
    # [feature] prop:ObjectGroup.inflate_pressure
    inflate_pressure: FloatProperty(
        name="Pressure (Pa)",
        default=OBJECT_GROUP_DEFAULTS["inflate_pressure"],
        min=0.0,
        soft_max=100.0,
        precision=3,
        description="Inflation pressure applied uniformly along face normals (Pa)",
    )  # pyright: ignore
    # [node] material.enable_skin
    # [feature] prop:ObjectGroup.enable_skin
    enable_skin: BoolProperty(
        name="Skin",
        default=OBJECT_GROUP_DEFAULTS["enable_skin"],
        description=(
            "Give the solid's surface a stretch stiffness of its own, separate "
            "from the interior: a taut skin over a soft body"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.skin_young_modulus
    # [feature] prop:ObjectGroup.skin_young_modulus
    skin_young_modulus: FloatProperty(
        name="Skin Young's Modulus (Pa)",
        default=OBJECT_GROUP_DEFAULTS["skin_young_modulus"],
        min=0.0,
        soft_max=1e6,
        precision=2,
        description=(
            "Stretch stiffness of the surface, in pascals: the surface "
            "resists stretching as a Shell with this Young's modulus "
            "(Density-Normalized off) would. Not divided by density"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.skin_poisson_ratio
    # [feature] prop:ObjectGroup.skin_poisson_ratio
    skin_poisson_ratio: FloatProperty(
        name="Skin Poisson's Ratio",
        default=OBJECT_GROUP_DEFAULTS["skin_poisson_ratio"],
        min=0.0001,
        max=0.4999,
        precision=4,
        description="Poisson's ratio of the surface's skin",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.enable_skin_strain_limit
    # [feature] prop:ObjectGroup.enable_skin_strain_limit
    enable_skin_strain_limit: BoolProperty(
        name="Skin Strain Limit",
        default=OBJECT_GROUP_DEFAULTS["enable_skin_strain_limit"],
        description="Limit how far the solid's skin can stretch",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.shear_limit_degrees
    # [feature] prop:ObjectGroup.shear_limit_degrees
    shear_limit_degrees: FloatProperty(
        name="Shear Limit",
        default=OBJECT_GROUP_DEFAULTS["shear_limit_degrees"],
        min=0.0,
        max=89.0,
        precision=1,
        description=(
            "Largest angle, in degrees, by which warp and weft may leave the right "
            "angle. Above 0 the Strain Limit acts along the threads alone, and both "
            "limits stay out of the way until three quarters of their value, so the "
            "cloth keeps its softness: 30 to 45 for woven cloth. 0 is none. Needs a UV map"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Stored and displayed as a percentage, like `strain_limit_percent`; the
    # encoder converts it to the wire fraction at the solver boundary.
    # [node] material.skin_strain_limit_percent
    # [feature] prop:ObjectGroup.skin_strain_limit_percent
    skin_strain_limit_percent: FloatProperty(
        name="Skin Strain Limit (%)",
        default=OBJECT_GROUP_DEFAULTS["skin_strain_limit_percent"],
        min=0.0,
        max=100.0,
        precision=2,
        subtype="PERCENTAGE",
        description="Maximum stretch of the skin beyond its rest length, as a "
        "percentage (1% allows 1% stretch)",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.enable_plasticity
    # [feature] prop:ObjectGroup.enable_plasticity
    enable_plasticity: BoolProperty(
        name="Plasticity",
        default=OBJECT_GROUP_DEFAULTS["enable_plasticity"],
        description="Enable plasticity (permanent deformation)",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.plasticity
    # [feature] prop:ObjectGroup.plasticity
    plasticity: FloatProperty(
        name="Theta",
        default=OBJECT_GROUP_DEFAULTS["plasticity"],
        min=0.0,
        soft_max=10.0,
        precision=2,
        description="Plasticity rate constant (0=elastic, 1=63%/s, 5=99%/s)",
    )  # pyright: ignore
    # [node] material.plasticity_threshold
    # [feature] prop:ObjectGroup.plasticity_threshold
    plasticity_threshold: FloatProperty(
        name="Threshold",
        default=OBJECT_GROUP_DEFAULTS["plasticity_threshold"],
        min=0.0,
        soft_max=1.0,
        precision=3,
        description="Dead zone around S=1. Plasticity only activates when |S-1| > threshold",
    )  # pyright: ignore
    # [node] material.enable_bend_plasticity
    # [feature] prop:ObjectGroup.enable_bend_plasticity
    enable_bend_plasticity: BoolProperty(
        name="Bend Plasticity",
        default=OBJECT_GROUP_DEFAULTS["enable_bend_plasticity"],
        description="Enable bending plasticity (hinge / rod-joint rest angle drifts)",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.bend_plasticity
    # [feature] prop:ObjectGroup.bend_plasticity
    bend_plasticity: FloatProperty(
        name="Bend Theta",
        default=OBJECT_GROUP_DEFAULTS["bend_plasticity"],
        min=0.0,
        soft_max=10.0,
        precision=2,
        description="Bending plasticity rate constant (0=elastic, higher=faster creep)",
    )  # pyright: ignore
    # [node] material.bend_plasticity_threshold
    # [feature] prop:ObjectGroup.bend_plasticity_threshold
    bend_plasticity_threshold: FloatProperty(
        name="Bend Threshold",
        default=OBJECT_GROUP_DEFAULTS["bend_plasticity_threshold"],
        min=0.0,
        soft_max=3.14159,
        precision=3,
        subtype="ANGLE",
        unit="ROTATION",
        description="Dead zone around rest angle. Plasticity activates when |θ-θ_rest| > threshold",
    )  # pyright: ignore
    # [node] material.bend_recovery
    # [feature] prop:ObjectGroup.bend_recovery
    bend_recovery: FloatProperty(
        name="Bend Recovery",
        default=OBJECT_GROUP_DEFAULTS["bend_recovery"],
        min=0.0,
        soft_max=10.0,
        precision=3,
        description=(
            "Rate, per second, at which a crease opens again toward the angle the "
            "cloth was built with. 0 keeps creases for good"
        ),
    )  # pyright: ignore
    # [node] material.bend_creep_max_speed
    # [feature] prop:ObjectGroup.bend_creep_max_speed
    bend_creep_max_speed: FloatProperty(
        name="Creep Max Speed",
        default=OBJECT_GROUP_DEFAULTS["bend_creep_max_speed"],
        min=0.0,
        soft_max=10.0,
        precision=3,
        description=(
            "Bending speed, in radians per second, above which creases stop forming and stop "
            "recovering, so cloth creases only where it rests. 0 is no limit"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.keep_folds
    # [feature] prop:ObjectGroup.keep_folds
    keep_folds: BoolProperty(
        name="Keeps Folds",
        default=OBJECT_GROUP_DEFAULTS["keep_folds"],
        description=(
            "Cloth bent tighter than the Fold Radius stays bent there, as real "
            "cloth creases. It also softens cloth where it lies over an edge"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.fold_radius
    # [feature] prop:ObjectGroup.fold_radius
    fold_radius: FloatProperty(
        name="Fold Radius",
        default=OBJECT_GROUP_DEFAULTS["fold_radius"],
        min=0.0001,
        soft_min=0.002,
        soft_max=0.05,
        precision=4,
        description=(
            "A larger radius keeps more folds: bends rounder than it spring back "
            "fully, tighter ones only in part. Keep it smaller than the bends the "
            "cloth hangs in by itself. A length in the scene, scaled by World "
            "Scaling before use"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.fold_share
    # [feature] prop:ObjectGroup.fold_share
    fold_share: FloatProperty(
        name="Fold Share",
        default=OBJECT_GROUP_DEFAULTS["fold_share"],
        min=0.0,
        max=1.0,
        precision=2,
        description=(
            "How much of a bend tighter than the Fold Radius stays once the cloth "
            "is let go. The rest springs back. At 1 all of it stays, and cloth "
            "over an edge gives way like a hinge"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.bend_friction
    # [feature] prop:ObjectGroup.bend_friction
    bend_friction: FloatProperty(
        name="Bend Friction",
        default=OBJECT_GROUP_DEFAULTS["bend_friction"],
        min=0.0,
        soft_max=200.0,
        precision=1,
        description=(
            "Threads rubbing on each other hold a soft bend: the largest curvature "
            "the cloth keeps once let go, in 1/m of the real cloth. 0 is none"
        ),
    )  # pyright: ignore
    # [node] material.bend_friction_range
    # [feature] prop:ObjectGroup.bend_friction_range
    bend_friction_range: FloatProperty(
        name="Bend Friction Range",
        default=OBJECT_GROUP_DEFAULTS["bend_friction_range"],
        min=0.01,
        soft_min=1.0,
        soft_max=100.0,
        precision=1,
        description=(
            "Change of curvature over which Bend Friction builds up. A smaller "
            "change springs back. Below about 5 the friction acts too strongly"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.bend_rest_angle_source
    # [feature] prop:ObjectGroup.bend_rest_angle_source
    bend_rest_angle_source: EnumProperty(
        name="Rest Angle",
        # Explicit numbers: FLAT and FROM_GEOMETRY were saved as 0 and 1 when
        # this list auto-numbered, so they keep those numbers.
        # FROM_REFERENCE replaced the retired `bend_rest_from_reference`
        # checkbox (`core.compat.scene_renames.migrate_bend_rest_reference` carries
        # a saved checkbox onto it).
        items=[
            ("FLAT", "Flat / Straight",
             "Start from flat (shell hinge θ₀=0) or straight (rod θ₀=π)",
             "NONE", 0),
            ("FROM_GEOMETRY", "From Initial Geometry",
             "Use the angle of the initial pose as rest", "NONE", 1),
            ("FROM_REFERENCE", "From Reference Geometry",
             "Each object takes its rest angle from its own reference: another "
             "object (a topological copy whose vertices were moved), one of its "
             "shape keys, or its shape-key mix (animated with it). Every object "
             "in the group must have one. Bending can change it from there, "
             "unless the mix is animated",
             "NONE", 2),
        ],
        default=OBJECT_GROUP_DEFAULTS.get("bend_rest_angle_source", "FLAT"),
        description="How the initial bending rest angle is populated",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.bend
    # [feature] prop:ObjectGroup.bend
    bend: FloatProperty(
        name="Bend Stiffness",
        default=OBJECT_GROUP_DEFAULTS["bend"],
        min=0.0,
        soft_max=100.0,
        precision=2,
        description="Bending stiffness of a shell or rod",
    )  # pyright: ignore
    # Credit: Material damping was requested by Geetaur (GitHub discussion
    # #61, issue #63).
    # [node] material.deformation_damping
    # [feature] prop:ObjectGroup.deformation_damping
    deformation_damping: FloatProperty(
        name="Deformation Damping",
        default=OBJECT_GROUP_DEFAULTS["deformation_damping"],
        min=0.0,
        soft_max=0.1,
        precision=4,
        description=(
            "Stiffness-proportional Rayleigh damping for stretch/membrane/solid "
            "deformation (seconds). Damps high-frequency deformation; 0 disables it"
        ),
    )  # pyright: ignore
    # [node] material.bending_damping
    # [feature] prop:ObjectGroup.bending_damping
    bending_damping: FloatProperty(
        name="Bending Damping",
        default=OBJECT_GROUP_DEFAULTS["bending_damping"],
        min=0.0,
        soft_max=0.1,
        precision=4,
        description=(
            "Stiffness-proportional Rayleigh damping for shell and rod bending "
            "(seconds), usually smaller than deformation damping; 0 disables it"
        ),
    )  # pyright: ignore
    # Credit: The intersection allowances were requested by kivig2 (GitHub
    # issue #138).
    # [node] material.allow_self_intersection
    # [feature] prop:ObjectGroup.allow_self_intersection
    allow_self_intersection: BoolProperty(
        name="Allow Self-Intersections",
        default=OBJECT_GROUP_DEFAULTS["allow_self_intersection"],
        description=(
            "Let an object pass through itself. Its parts get no contact "
            "with each other and an overlap is never reported, so a folding "
            "cloth crosses its own layers. It covers each object assigned to "
            "this group on its own, so two of them meeting is an inter-object "
            "overlap, which this does not allow"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Which of the group's objects the allowance above reaches. The allowance
    # is per OBJECT all the way down (the frontend resolves it into one policy
    # byte per vertex from the object's own material), so narrowing it to a
    # subset costs nothing downstream and is the honest granularity: a scene
    # usually arrives with ONE garment tangled, and flagging the whole group
    # buys silence about the others as well.
    #
    # The default is True so a group that never opens this list behaves
    # exactly as it did before the list existed, which is also what a `.blend`
    # saved before it reads back.
    # [node] material.allow_self_intersection_all_objects
    # [feature] prop:ObjectGroup.allow_self_intersection_all_objects
    allow_self_intersection_all_objects: BoolProperty(
        name="Apply to All Objects",
        default=OBJECT_GROUP_DEFAULTS["allow_self_intersection_all_objects"],
        description=(
            "Give every object assigned to this group the self-intersection "
            "allowance. Turn it off to name the objects individually, and "
            "only the objects in the list below are allowed to overlap "
            "themselves"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] allow_intersection.allowance
    # [feature] prop:ObjectGroup.allow_self_intersection_objects
    allow_self_intersection_objects: CollectionProperty(
        type=IntersectionAllowanceObject, options=NOT_ANIMATABLE
    )  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:ObjectGroup.allow_self_intersection_objects_index
    allow_self_intersection_objects_index: IntProperty(
        name="Selected Object",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.allow_inter_object_intersection
    # [feature] prop:ObjectGroup.allow_inter_object_intersection
    allow_inter_object_intersection: BoolProperty(
        name="Allow Inter-Object Intersections",
        default=OBJECT_GROUP_DEFAULTS["allow_inter_object_intersection"],
        description=(
            "Let an object pass through every other object, including other "
            "objects in this group and static colliders, but not the "
            "invisible walls and spheres. Such pairs get no contact and are "
            "never reported. Only one of the two sides has to enable it, so "
            "setting it on a garment also lets it pass through the body it is "
            "fitted to"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.allow_inter_object_intersection_all_objects
    # [feature] prop:ObjectGroup.allow_inter_object_intersection_all_objects
    allow_inter_object_intersection_all_objects: BoolProperty(
        name="Apply to All Objects",
        default=OBJECT_GROUP_DEFAULTS[
            "allow_inter_object_intersection_all_objects"
        ],
        description=(
            "Give every object assigned to this group the inter-object "
            "allowance. Turn it off to name the objects individually, and "
            "only the objects in the list below pass through other objects"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] allow_intersection.allowance
    # [feature] prop:ObjectGroup.allow_inter_object_intersection_objects
    allow_inter_object_intersection_objects: CollectionProperty(
        type=IntersectionAllowanceObject, options=NOT_ANIMATABLE
    )  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:ObjectGroup.allow_inter_object_intersection_objects_index
    allow_inter_object_intersection_objects_index: IntProperty(
        name="Selected Object",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # The narrower sibling of the allowance above: it covers only a pair whose
    # two objects are assigned to DIFFERENT groups, so the objects of one
    # group keep colliding with each other while they pass through the rest
    # of the scene. A group holds one type, so a STATIC collider never shares
    # a group with a dynamic object and is always part of that rest. Which of
    # this group's objects carry it is per object, exactly like the other two.
    # [node] material.allow_inter_group_intersection
    # [feature] prop:ObjectGroup.allow_inter_group_intersection
    allow_inter_group_intersection: BoolProperty(
        name="Allow Inter-Group Intersections",
        default=OBJECT_GROUP_DEFAULTS["allow_inter_group_intersection"],
        description=(
            "Let an object pass through every object assigned to a different "
            "group, including static colliders, but not the invisible walls "
            "and spheres. Objects in this same group still collide with each "
            "other. Such pairs get no contact and are never reported. Only "
            "one of the two sides has to enable it"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.allow_inter_group_intersection_all_objects
    # [feature] prop:ObjectGroup.allow_inter_group_intersection_all_objects
    allow_inter_group_intersection_all_objects: BoolProperty(
        name="Apply to All Objects",
        default=OBJECT_GROUP_DEFAULTS[
            "allow_inter_group_intersection_all_objects"
        ],
        description=(
            "Give every object assigned to this group the inter-group "
            "allowance. Turn it off to name the objects individually, and "
            "only the objects in the list below pass through objects of "
            "other groups"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] allow_intersection.allowance
    # [feature] prop:ObjectGroup.allow_inter_group_intersection_objects
    allow_inter_group_intersection_objects: CollectionProperty(
        type=IntersectionAllowanceObject, options=NOT_ANIMATABLE
    )  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:ObjectGroup.allow_inter_group_intersection_objects_index
    allow_inter_group_intersection_objects_index: IntProperty(
        name="Selected Object",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Not a pair rule but a starting-state one: the pairs this group's objects
    # START the simulation intersecting with are exempted from contact for the
    # whole run, and every other pair keeps full contact. For a garment posed
    # by a rig, whose fold (an armpit) crosses itself or the body at the start
    # frame. Per object like the other three, and either side is enough.
    # [node] material.allow_existing_intersection
    # [feature] prop:ObjectGroup.allow_existing_intersection
    allow_existing_intersection: BoolProperty(
        name="Allow Existing Intersections",
        default=OBJECT_GROUP_DEFAULTS["allow_existing_intersection"],
        description=(
            "Start from a pose that already intersects. The places where an "
            "object crosses itself or another object at the start frame, or "
            "sits closer than the contact offset, pass through each other for "
            "the whole simulation instead of stopping the build. Everywhere "
            "else keeps full contact, and a new intersection still stops the "
            "run. It does not untangle anything. Only one of the two sides has "
            "to enable it"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.allow_existing_intersection_all_objects
    # [feature] prop:ObjectGroup.allow_existing_intersection_all_objects
    allow_existing_intersection_all_objects: BoolProperty(
        name="Apply to All Objects",
        default=OBJECT_GROUP_DEFAULTS[
            "allow_existing_intersection_all_objects"
        ],
        description=(
            "Give every object assigned to this group the existing-"
            "intersection allowance. Turn it off to name the objects "
            "individually, and only the objects in the list below may start "
            "intersecting"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] allow_intersection.allowance
    # [feature] prop:ObjectGroup.allow_existing_intersection_objects
    allow_existing_intersection_objects: CollectionProperty(
        type=IntersectionAllowanceObject, options=NOT_ANIMATABLE
    )  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:ObjectGroup.allow_existing_intersection_objects_index
    allow_existing_intersection_objects_index: IntProperty(
        name="Selected Object",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Allow Rest Proximity: a checkbox and the DISTANCE it ships while on. The
    # pairs of elements that share no vertex and start closer than the
    # distance are linked at the scene-build check exactly as Allow Existing
    # Intersections links a tangled pair, so they keep no contact for the
    # whole run. For a dense fiber network (a felt) whose fibers start nearly
    # touching. One value for the whole group; between two groups the mean of
    # the two is the distance. Scaled by World Scaling like the contact gap. Not
    # on SAND. Off ships 0, and keeps the distance for when it is turned on.
    # [node] material.allow_rest_proximity
    # [feature] prop:ObjectGroup.allow_rest_proximity
    allow_rest_proximity: BoolProperty(
        name="Allow Rest Proximity",
        default=OBJECT_GROUP_DEFAULTS["allow_rest_proximity"],
        description=(
            "Let the pairs that start closer than a distance pass through each "
            "other for the whole simulation, with no contact; pairs farther "
            "apart keep full contact. For dense fiber networks such as felt, "
            "whose fibers start nearly touching"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.rest_proximity_distance
    # [feature] prop:ObjectGroup.rest_proximity_distance
    rest_proximity_distance: FloatProperty(
        name="Distance",
        default=OBJECT_GROUP_DEFAULTS["rest_proximity_distance"],
        min=0.0,
        soft_max=0.01,
        precision=4,
        description=(
            "Pairs that start closer than this pass through each other. "
            "Between two groups the mean of their two distances is used, so "
            "one side alone covers half its distance (scaled by World Scaling "
            "before use)"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.bend_warp
    # [feature] prop:ObjectGroup.bend_warp
    bend_warp: FloatProperty(
        name="Bending Stiffness (Warp)",
        default=OBJECT_GROUP_DEFAULTS["bend_warp"],
        min=0.0,
        # Same units as Bending Stiffness, but the useful range runs far higher
        # than that slider's soft cap suggests: bending resists gravity as
        # B / (rho g L^3), so a sheet several times the calibration specimen
        # needs orders of magnitude more. A 5-unit sheet needs about 1e6 before
        # the two directions visibly part. Soft, so any value can still be typed.
        soft_max=1.0e7,
        precision=2,
        description=(
            "Extra bending stiffness for the warp (UV X) fibers, added on top "
            "of Bending Stiffness. 0 keeps bending the same in every "
            "direction. Needs a UV map"
        ),
        update=_invalidate_overlay_from_group,
    )  # pyright: ignore
    # [node] material.bend_weft
    # [feature] prop:ObjectGroup.bend_weft
    bend_weft: FloatProperty(
        name="Bending Stiffness (Weft)",
        default=OBJECT_GROUP_DEFAULTS["bend_weft"],
        min=0.0,
        # Same units as Bending Stiffness, but the useful range runs far higher
        # than that slider's soft cap suggests: bending resists gravity as
        # B / (rho g L^3), so a sheet several times the calibration specimen
        # needs orders of magnitude more. A 5-unit sheet needs about 1e6 before
        # the two directions visibly part. Soft, so any value can still be typed.
        soft_max=1.0e7,
        precision=2,
        description=(
            "Extra bending stiffness for the weft (UV Y) fibers, added on top "
            "of Bending Stiffness. 0 keeps bending the same in every "
            "direction. Needs a UV map"
        ),
        update=_invalidate_overlay_from_group,
    )  # pyright: ignore
    # [node] material.warp_scale
    # [feature] prop:ObjectGroup.warp_scale
    warp_scale: FloatProperty(
        name="Stretch Scale (Warp)",
        default=OBJECT_GROUP_DEFAULTS["warp_scale"],
        min=1e-4,
        soft_min=0.01,
        soft_max=10.0,
        precision=3,
        description=(
            "Factor on the stretch stiffness along the warp (UV X) threads. 1 "
            "leaves Young's Modulus as it is. Baraff-Witkin only; needs a UV map"
        ),
        update=_invalidate_overlay_from_group,
    )  # pyright: ignore
    # [node] material.weft_scale
    # [feature] prop:ObjectGroup.weft_scale
    weft_scale: FloatProperty(
        name="Stretch Scale (Weft)",
        default=OBJECT_GROUP_DEFAULTS["weft_scale"],
        min=1e-4,
        soft_min=0.01,
        soft_max=10.0,
        precision=3,
        description=(
            "Factor on the stretch stiffness along the weft (UV Y) threads. 1 "
            "leaves Young's Modulus as it is. Baraff-Witkin only; needs a UV map"
        ),
        update=_invalidate_overlay_from_group,
    )  # pyright: ignore
    # [node] material.enable_shear_ratio
    # [feature] prop:ObjectGroup.enable_shear_ratio
    enable_shear_ratio: BoolProperty(
        name="Woven Shear",
        default=OBJECT_GROUP_DEFAULTS["enable_shear_ratio"],
        description=(
            "Set the stiffness against warp and weft turning toward each other by "
            "itself, as woven cloth needs. Off, Poisson's Ratio sets it, which makes "
            "cloth stiffer on the bias than along its threads. Baraff-Witkin only; "
            "needs a UV map"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.shear_ratio
    # [feature] prop:ObjectGroup.shear_ratio
    shear_ratio: FloatProperty(
        name="Shear Ratio",
        default=OBJECT_GROUP_DEFAULTS["shear_ratio"],
        min=0.0,
        soft_max=1.0,
        precision=3,
        description=(
            "Shear stiffness as a share of the stretch stiffness. Woven cloth is "
            "about 0.05: it hangs in deep folds and stretches on the bias"
        ),
    )  # pyright: ignore
    # [node] material.shrink_x
    # [feature] prop:ObjectGroup.shrink_x
    shrink_x: FloatProperty(
        name="Shrink X",
        default=OBJECT_GROUP_DEFAULTS["shrink_x"],
        min=0.1,
        soft_max=2.0,
        precision=2,
        description=(
            "Scale factor along the UV X direction; <1 shrinks, >1 extends. "
            "Keyframe it to shrink gradually over the solve. A keyframed shrink "
            "cannot be combined with a strain limit, nor with plasticity "
            "anywhere in the scene"
        ),
        update=_invalidate_overlay_from_group,
    )  # pyright: ignore
    # [node] material.shrink_y
    # [feature] prop:ObjectGroup.shrink_y
    shrink_y: FloatProperty(
        name="Shrink Y",
        default=OBJECT_GROUP_DEFAULTS["shrink_y"],
        min=0.1,
        soft_max=2.0,
        precision=2,
        description=(
            "Scale factor along the UV Y direction; <1 shrinks, >1 extends. "
            "Keyframe it to shrink gradually over the solve. A keyframed shrink "
            "cannot be combined with a strain limit, nor with plasticity "
            "anywhere in the scene"
        ),
        update=_invalidate_overlay_from_group,
    )  # pyright: ignore
    # [node] material.shrink
    # [feature] prop:ObjectGroup.shrink
    shrink: FloatProperty(
        name="Shrink",
        default=OBJECT_GROUP_DEFAULTS["shrink"],
        min=0.1,
        soft_max=2.0,
        precision=2,
        description=(
            "Uniform scale factor for solid material; <1 shrinks, >1 extends. "
            "Keyframe it to shrink gradually over the solve. A keyframed shrink "
            "cannot be combined with plasticity anywhere in the scene"
        ),
    )  # pyright: ignore
    # [node] material.length_factor
    # [feature] prop:ObjectGroup.length_factor
    length_factor: FloatProperty(
        name="Shrink",
        default=OBJECT_GROUP_DEFAULTS["length_factor"],
        min=0.1,
        soft_max=2.0,
        precision=2,
        description=(
            "Rest-length scale for rod edges; <1 shrinks the rod, "
            ">1 extends it. Maps to the solver's 'length-factor' "
            "rod parameter"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

    # The tetrahedralizer backend picker and its overrides moved to a
    # per-object surface on AssignedObject (see state_types.py); the group
    # only keeps tet_object_selection above to choose which object to edit,
    # mirroring Velocity Overwrite.

    # [node] material.stitch_stiffness
    # [feature] prop:ObjectGroup.stitch_stiffness
    stitch_stiffness: FloatProperty(
        name="Stitch Stiffness",
        default=OBJECT_GROUP_DEFAULTS["stitch_stiffness"],
        min=0.0,
        soft_max=10000.0,
        precision=2,
        description="Stiffness factor for stitch constraints",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] material.stitch_weld
    # [feature] prop:ObjectGroup.stitch_weld
    stitch_weld: BoolProperty(
        name="Weld Stitches",
        default=OBJECT_GROUP_DEFAULTS["stitch_weld"],
        description=(
            "Join the two ends of every loose edge into one vertex, so the "
            "cloth stretches and bends across the seam as if it were not "
            "there. The ends must start together"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:ObjectGroup.show_parameters
    show_parameters: BoolProperty(
        name="Material Params",
        default=OBJECT_GROUP_DEFAULTS["show_parameters"],
        description="Toggle visibility of group parameters",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] group
    # [feature] prop:ObjectGroup.active
    active: BoolProperty(
        name="Active",
        default=OBJECT_GROUP_DEFAULTS["active"],
        description="Indicates if the group is active",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] group.show_color
    # [feature] prop:ObjectGroup.show_overlay_color
    show_overlay_color: BoolProperty(  # pyright: ignore
        name="Overlay Color",
        default=OBJECT_GROUP_DEFAULTS["show_overlay_color"],
        description="Toggle visibility of overlay color",
        update=update_overlay_color,
        options=NOT_ANIMATABLE,
    )
    # [node] none: which box is open
    # [feature] prop:ObjectGroup.show_stats
    show_stats: BoolProperty(
        name="Stats",
        default=OBJECT_GROUP_DEFAULTS["show_stats"],
        description="Toggle visibility of object information",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:ObjectGroup.show_pin
    show_pin: BoolProperty(
        name="Pins",
        default=OBJECT_GROUP_DEFAULTS["show_pin"],
        description="Show or hide the pins, or a Static group's Transform section",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:ObjectGroup.show_pdrd_hinge
    show_pdrd_hinge: BoolProperty(
        name="Hinge",
        default=OBJECT_GROUP_DEFAULTS["show_pdrd_hinge"],
        description="Expand the per-object PDRD hinge controls",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] group.pin_size
    # [feature] prop:ObjectGroup.pin_overlay_size
    pin_overlay_size: FloatProperty(
        name="Pin Size",
        default=OBJECT_GROUP_DEFAULTS["pin_overlay_size"],
        min=4.0,
        max=32.0,
        description="Size of pin overlay circles",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: which box is open
    # [feature] prop:ObjectGroup.show_group
    show_group: BoolProperty(
        name="Show Group",
        default=OBJECT_GROUP_DEFAULTS["show_group"],
        description="Toggle visibility of group contents",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] pin.vertex_group
    # [feature] prop:ObjectGroup.pin_vertex_group_items
    pin_vertex_group_items: EnumProperty(
        name="Vertex Groups",
        **kept_by_name("pin_vertex_group_items", get_vertex_group_items),
        description="Select a vertex group to pin",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore

# One lock per animatable material property, generated rather than written out
# 32 times. Blender reads these off the class annotations at registration, so
# they must be added before register() runs, which is what module scope gives.
#
# The lock guards against a TOOL overwriting the value (presets, copy-paste
# material), following Blender's own lock_location. It does not mute an
# F-curve: a locked Transform channel still animates, and so does this one.
for _lockable in LOCKABLE_MATERIAL_PROPS:
    # [node] lock_material.parameters
    # [feature] prop:ObjectGroup.lock_*
    ObjectGroup.__annotations__[lock_name(_lockable)] = BoolProperty(
        name="Lock",
        default=False,
        description=(
            "Protect this value from material presets and from pasting "
            "material parameters. Keyframes still apply"
        ),
        options=NOT_ANIMATABLE,
    )
