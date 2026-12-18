# File: state_types.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
from bpy.props import (  # pyright: ignore
    BoolProperty,
    CollectionProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import PropertyGroup  # pyright: ignore

# Every Blender frame a key, a window or a checkpoint sits on stops at the
# last frame a timeline holds: no solve reaches a later one, and the panel's
# own Add buttons take the current frame, which never passes it.
from ..core.limits import MAX_TIMELINE_FRAME
from ..models.enum_props import EnumProperty
from ..models.material_maps import SOURCE_TYPE_ITEMS


# Blender makes every property keyframable unless `options` says otherwise, and
# whatever is passed REPLACES the default `{'ANIMATABLE'}` rather than adding to
# it, so an empty set is how a property refuses an F-curve.
#
# Carry this on every property the encoder does not sample over time. The
# encoder samples a few scene settings (`SCENE_ANIM_KEYS` in
# core/encoder/scene_anim.py) and a group's material sliders
# (`ANIMATABLE_MATERIAL_PROPS` in models/material_locks.py) across the frame
# range and ships a schedule; every other value is read once, at the starting
# frame, and never revisited. Leaving the default on one of those puts a
# working keyframe button in front of the artist, records their curve in the
# .blend, and then ignores it for the whole solve, which is indistinguishable
# from the feature being broken. Display toggles and list indices carry it
# too: nothing samples them either, so the rule stays one sentence.
#
# The properties WITHOUT this are the animatable set, and they are exactly the
# list the encoder samples. Adding a sampled parameter to one and not the other
# is what makes a keyframe silently do nothing, so change them together. A
# curve a saved file still carries on any other add-on property is refused at
# encode, by path (core/encoder/curve_refusal.py).
NOT_ANIMATABLE: set = set()


def display_name_property(label: str, *, allow_empty: bool, key: str = "name", **kwargs):
    """A StringProperty, stored under *key*, that keeps only a name the user
    can read.

    The value is kept where a plain StringProperty keeps it (the ID property
    of that name), so files saved before keep their names. A value
    ``core.display_names`` refuses is not stored: typed or pasted into the
    panel, the field keeps its old name, as it does for any refused edit.
    The MCP tools and the Python API ask the same function before writing,
    so they refuse with its reason instead.
    """
    from ..core.display_names import name_text_refusal

    def get(self):
        return self.get(key, "")

    def set(self, value):
        refusal = name_text_refusal(label, value, allow_empty=allow_empty)
        if refusal:
            raise ValueError(refusal)
        self[key] = value

    return StringProperty(get=get, set=set, **kwargs)


def _material_map_items():
    """Enum items for the parameter a spatial map drives.

    A plain list, not a dynamic callback: the set is fixed by what the solver
    can vary per element, so there is nothing to resolve at draw time and no
    retained-string hazard.
    """
    from ..models.material_maps import enum_items
    return enum_items()


def _invalidate_overlay(self=None, ctx=None):
    """Bump overlay version for any batch cache that tracks `overlay_version`.

    Suitable for use as a PropertyGroup `update=` callback.
    """
    from ..models.groups import invalidate_overlays
    invalidate_overlays()


class FetchedFrameItem(PropertyGroup):
    # [feature] prop:FetchedFrameItem.value
    value: IntProperty(name="Frame", default=0, options=NOT_ANIMATABLE)  # pyright: ignore
    # The project the frame was fetched from. Every entry of a scene's record
    # names the same one; empty in a record saved before it was kept.
    # [feature] prop:FetchedFrameItem.project
    project: StringProperty(name="Project Name", default="", options=NOT_ANIMATABLE)  # pyright: ignore
    # The run (the server's ``run_id``) the add-on knew the frames to be of
    # when the record last took a frame. Every entry names the same one;
    # empty when no run was named.
    # [feature] prop:FetchedFrameItem.run
    run: StringProperty(name="Run", default="", options=NOT_ANIMATABLE)  # pyright: ignore


class CheckpointFrameItem(PropertyGroup):
    """A single saved checkpoint for the Resume-From dialog UIList, as the
    Blender frame it saved."""

    # [feature] prop:CheckpointFrameItem.frame
    frame: IntProperty(name="Frame", default=0, options=NOT_ANIMATABLE)  # pyright: ignore


class SaveCheckpointFrameItem(PropertyGroup):
    """A user-requested frame at which the solver saves a resumable state.

    ``frame`` is the Blender 1-based frame the artist enters in the "Save
    Checkpoints" UIList. The encoder converts it to the solver's 0-based
    frame index before it ships to the backend.
    """

    # [feature] prop:SaveCheckpointFrameItem.frame
    frame: IntProperty(name="Frame", default=1, min=1, max=MAX_TIMELINE_FRAME, options=NOT_ANIMATABLE)  # pyright: ignore


class MergePairItem(PropertyGroup):
    # [feature] prop:MergePairItem.object_a
    object_a: StringProperty(name="Object A", default="")  # pyright: ignore
    # [feature] prop:MergePairItem.object_b
    object_b: StringProperty(name="Object B", default="")  # pyright: ignore
    # [feature] prop:MergePairItem.object_a_uuid
    object_a_uuid: StringProperty()  # pyright: ignore
    # [feature] prop:MergePairItem.object_b_uuid
    object_b_uuid: StringProperty()  # pyright: ignore
    # [feature] prop:MergePairItem.cross_stitch_json
    cross_stitch_json: StringProperty(
        name="Cross Stitch JSON",
        default="",
        description="Explicit cross-object stitch data captured at snap time",
        options={"HIDDEN"},
    )  # pyright: ignore
    # [feature] prop:MergePairItem.stitch_stiffness
    stitch_stiffness: FloatProperty(
        name="Stitch Stiffness",
        # Direct stiffness factor for the cross-object stitch force: the solver
        # scales the stitch gradient and Hessian by this value, with no mass or
        # dt normalization. Raise it to hold seams harder.
        default=1.0,
        min=0.0,
        soft_max=10000.0,
        precision=2,
        description="Stiffness for generated cross-object stitch constraints",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:MergePairItem.show_stitch
    show_stitch: BoolProperty(
        name="Show Stitch",
        default=True,
        description="Show stitch visualization for this merge pair",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore


class DynParamKeyframe(PropertyGroup):
    """A single keyframe for a dynamic scene parameter."""

    # [feature] prop:DynParamKeyframe.frame
    frame: IntProperty(
        name="Frame",
        default=1,
        min=1,
        max=MAX_TIMELINE_FRAME,
        description="Frame number for this keyframe",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:DynParamKeyframe.gravity_value
    gravity_value: FloatVectorProperty(
        name="Gravity (m/s\u00b2)",
        subtype="XYZ",
        size=3,
        default=(0.0, 0.0, -9.8),
        precision=2,
        description="Gravity acceleration vector",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:DynParamKeyframe.wind_direction_value
    wind_direction_value: FloatVectorProperty(
        name="Direction",
        subtype="XYZ",
        size=3,
        default=(0.0, 0.0, 0.0),
        description="Wind direction vector",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:DynParamKeyframe.wind_strength_value
    wind_strength_value: FloatProperty(
        name="Strength (m/s)",
        default=0.0,
        min=0.0,
        max=1000.0,
        precision=2,
        description="Wind strength",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:DynParamKeyframe.scalar_value
    scalar_value: FloatProperty(
        name="Value",
        default=0.0,
        min=0.0,
        precision=4,
        description="Scalar parameter value",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:DynParamKeyframe.use_hold
    use_hold: BoolProperty(
        name="Hold",
        default=False,
        description="Hold the previous keyframe value (step function)",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore


class DynParamItem(PropertyGroup):
    """A dynamic parameter entry with its keyframes."""

    # [feature] prop:DynParamItem.param_type
    param_type: EnumProperty(
        name="Parameter",
        items=[
            ("GRAVITY", "Gravity", "Dynamic gravity"),
            ("WIND", "Wind", "Dynamic wind"),
            ("AIR_DENSITY", "Air Density", "Dynamic air density"),
            ("AIR_FRICTION", "Air Friction", "Dynamic air friction"),
            ("VERTEX_AIR_DAMP", "Vertex Air Damping", "Dynamic vertex air damping"),
        ],
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:DynParamItem.keyframes
    keyframes: CollectionProperty(type=DynParamKeyframe)  # pyright: ignore
    # [feature] prop:DynParamItem.keyframes_index
    keyframes_index: IntProperty(default=0, options=NOT_ANIMATABLE)  # pyright: ignore


class InvisibleColliderKeyframe(PropertyGroup):
    """A single keyframe for an invisible collider."""

    # [feature] prop:InvisibleColliderKeyframe.frame
    frame: IntProperty(
        name="Frame",
        default=1,
        min=1,
        max=MAX_TIMELINE_FRAME,
        description="Frame number for this keyframe",
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:InvisibleColliderKeyframe.position
    position: FloatVectorProperty(
        name="Position",
        subtype="XYZ",
        size=3,
        default=(0.0, 0.0, 0.0),
        precision=3,
        description="Collider position at this keyframe",
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:InvisibleColliderKeyframe.radius
    radius: FloatProperty(
        name="Radius",
        default=1.0,
        min=0.001,
        precision=3,
        description="Sphere radius at this keyframe",
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:InvisibleColliderKeyframe.use_hold
    use_hold: BoolProperty(
        name="Hold",
        default=False,
        description="Hold the previous keyframe value (step function)",
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore


def _invalidate_collider_overlay():
    """Bump overlay version so the collider batch cache rebuilds.

    Plain tag_redraw isn't enough: overlay.py gates collider batch rebuilds
    on state.overlay_version, so the cache keeps the pre-toggle batches
    until the version bumps.
    """
    from ..models.groups import invalidate_overlays
    invalidate_overlays()


class InvisibleColliderItem(PropertyGroup):
    """An invisible collider (wall or sphere) with optional keyframes."""

    # [feature] prop:InvisibleColliderItem.collider_type
    collider_type: EnumProperty(
        name="Type",
        items=[
            ("WALL", "Wall", "Infinite plane collider"),
            ("SPHERE", "Sphere", "Sphere collider"),
        ],
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:InvisibleColliderItem.name
    name: display_name_property(
        "The collider name", allow_empty=False,
        name="Name",
        description="Display name for this collider",
    )  # pyright: ignore
    # [feature] prop:InvisibleColliderItem.position
    position: FloatVectorProperty(
        name="Position",
        subtype="XYZ",
        size=3,
        default=(0.0, 0.0, 0.0),
        precision=3,
        description="Point on plane (wall) or center (sphere)",
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:InvisibleColliderItem.normal
    normal: FloatVectorProperty(
        name="Normal",
        subtype="XYZ",
        size=3,
        default=(0.0, 0.0, 1.0),
        precision=3,
        description="Outer normal direction (wall only)",
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:InvisibleColliderItem.radius
    radius: FloatProperty(
        name="Radius",
        default=1.0,
        min=0.001,
        precision=3,
        description="Sphere radius",
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:InvisibleColliderItem.hemisphere
    hemisphere: BoolProperty(
        name="Hemisphere",
        default=False,
        description="Bowl shape (top half open)",
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:InvisibleColliderItem.invert
    invert: BoolProperty(
        name="Invert",
        default=False,
        description="Collision on inside of sphere",
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:InvisibleColliderItem.contact_gap
    contact_gap: FloatProperty(
        name="Contact Gap",
        default=0.001,
        min=0.0,
        precision=4,
        description="Contact gap tolerance (scaled by World Scaling before use)",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:InvisibleColliderItem.friction
    friction: FloatProperty(
        name="Friction",
        default=0.0,
        min=0.0,
        max=1.0,
        precision=2,
        description="Friction coefficient",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:InvisibleColliderItem.thickness
    thickness: FloatProperty(
        name="Thickness",
        default=1.0,
        min=1e-5,
        precision=4,
        subtype="DISTANCE",
        unit="LENGTH",
        description=(
            "Maximum penetration depth. If a vertex is embedded deeper than "
            "this inside the collider, it passes through — contact and CCD "
            "are both ignored. Must be > 0."
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:InvisibleColliderItem.enable_active_duration
    enable_active_duration: BoolProperty(
        name="Active Duration",
        default=False,
        description="If set, collider stops acting at the specified Blender frame",
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:InvisibleColliderItem.active_duration
    active_duration: IntProperty(
        name="Active Until (frame)",
        default=60,
        min=1,
        max=MAX_TIMELINE_FRAME,
        description="First Blender frame at which this collider is no longer active. The cutoff is exclusive: frame < END_FRAME is active, frame >= END_FRAME is not. Substeps of the transition TO END_FRAME already run without the collider, so the displayed state carries no residual effect",
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:InvisibleColliderItem.show_preview
    show_preview: BoolProperty(
        name="Preview",
        default=False,
        description="Show collider preview in viewport",
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:InvisibleColliderItem.keyframes
    keyframes: CollectionProperty(type=InvisibleColliderKeyframe)  # pyright: ignore
    # [feature] prop:InvisibleColliderItem.keyframes_index
    keyframes_index: IntProperty(default=0, options=NOT_ANIMATABLE)  # pyright: ignore


class VelocityKeyframe(PropertyGroup):
    # [feature] prop:VelocityKeyframe.frame
    frame: IntProperty(
        name="Frame", default=1, min=1, max=MAX_TIMELINE_FRAME,
        description="Frame at which this velocity is applied",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Per-component overwrite gates. A keyframe overwrites the translational
    # velocity only when enable_translational is on, and the angular velocity
    # only when enable_angular is on (either or both). This decouples the two:
    # a pure-spin keyframe (angular only) no longer zeros the translation, and
    # a pure-translation keyframe (linear only) does not emit a spin.
    # [feature] prop:VelocityKeyframe.enable_translational
    enable_translational: BoolProperty(
        name="Enable Translational Velocity Overwrite",
        default=True,
        description="Overwrite the object's translational velocity at this frame",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:VelocityKeyframe.direction
    direction: FloatVectorProperty(
        name="Direction", subtype="XYZ", size=3,
        default=(0.0, 0.0, 0.0),
        description="Velocity direction (normalized before use)",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:VelocityKeyframe.speed
    speed: FloatProperty(
        name="Speed (m/s)", default=0.0, min=0.0, precision=2,
        description="Velocity magnitude",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Angular (spin) component, shown only for solid / shell / PDRD. The axis
    # is one of the body's principal axes (like the PDRD hinge axle); the
    # solver resolves the world axis from the live geometry each firing, so it
    # tracks the simulated pose. Speed is signed (right-hand rule).
    # [feature] prop:VelocityKeyframe.enable_angular
    enable_angular: BoolProperty(
        name="Enable Angular Velocity Overwrite",
        default=False,
        description="Overwrite the object's angular (spin) velocity at this frame",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:VelocityKeyframe.angular_axis
    angular_axis: EnumProperty(
        name="Spin Axis",
        items=[
            ("PC1", "Principal Axis 1", "Largest-extent principal axis, resolved dynamically from the simulated geometry"),
            ("PC2", "Principal Axis 2", "Middle-extent principal axis, resolved dynamically from the simulated geometry"),
            ("PC3", "Principal Axis 3", "Smallest-extent principal axis (the usual axle for a flat gear or disk), resolved dynamically"),
            ("X", "World X", "Fixed world X axis"),
            ("Y", "World Y", "Fixed world Y axis"),
            ("Z", "World Z", "Fixed world Z axis"),
            ("CUSTOM", "Custom Axis", "User-specified fixed world-space axis (set below)"),
        ],
        default="PC3",
        description=(
            "Axis to spin about. Principal axes (PC1-3) track the simulated "
            "geometry; World X/Y/Z and Custom are fixed world-space directions"
        ),
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:VelocityKeyframe.angular_axis_custom
    angular_axis_custom: FloatVectorProperty(
        name="Custom Axis", subtype="XYZ", size=3,
        default=(0.0, 0.0, 1.0),
        description="Custom world-space spin axis (normalized before use); used when Spin Axis is Custom",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:VelocityKeyframe.angular_speed
    angular_speed: FloatProperty(
        name="Angular Speed (°/s)", default=0.0, precision=2,
        description="Signed spin speed in degrees per second about the chosen axis (0 = no spin)",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:VelocityKeyframe.preview
    preview: BoolProperty(
        name="Preview Direction",
        default=False,
        description="Show velocity direction in viewport",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore


class CollisionWindowEntry(PropertyGroup):
    # [feature] prop:CollisionWindowEntry.frame_start
    frame_start: IntProperty(
        name="Start Frame", default=1, min=1, max=MAX_TIMELINE_FRAME,
        description="Frame when collision becomes active",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:CollisionWindowEntry.frame_end
    frame_end: IntProperty(
        name="End Frame", default=60, min=1, max=MAX_TIMELINE_FRAME,
        description="Frame when collision becomes inactive",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore


class StaticOpItem(PropertyGroup):
    """UI-assigned move/spin/scale op for a static moving object.

    The three supported ops mirror the subset of pin ops that make sense
    for whole-object motion. They compose in list order inside the
    pin-shell that drives an animated static object on the solver side.
    """

    def _on_overlay_changed(self, context):
        from ..models.groups import invalidate_overlays
        invalidate_overlays()

    # [feature] prop:StaticOpItem.show_overlay
    show_overlay: BoolProperty(
        name="Show Overlay",
        default=False,
        description="Show this op's preview in the 3D viewport",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:StaticOpItem.op_type
    op_type: EnumProperty(
        name="Type",
        items=[
            ("MOVE_BY", "Move By", "Translate by a delta over time"),
            ("SPIN", "Spin", "Rotate around an axis over time"),
            ("SCALE", "Scale", "Scale from a center over time"),
        ],
        default="MOVE_BY",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Move By
    # [feature] prop:StaticOpItem.delta
    delta: FloatVectorProperty(
        name="Delta (m)", subtype="XYZ", default=(0.0, 0.0, 0.0),
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Spin, always around the object origin
    # [feature] prop:StaticOpItem.spin_axis
    spin_axis: FloatVectorProperty(
        name="Axis", subtype="XYZ", default=(0.0, 0.0, 1.0),
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:StaticOpItem.spin_angular_velocity
    spin_angular_velocity: FloatProperty(
        name="Angular Velocity (\u00b0/s)",
        default=360.0,
        # Authored degrees per ANIMATION second. STATIC ops ship this raw
        # (angular_velocity_anim) and the decoder applies Time Scale from
        # the Param payload; pin ops apply Time Scale at encode.
        description="Degrees per second",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Scale, always around the object origin
    # [feature] prop:StaticOpItem.scale_factor
    scale_factor: FloatProperty(name="Factor", default=1.0, min=0.01, update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # Common time range (in frames; converted to seconds at encode time)
    # [feature] prop:StaticOpItem.frame_start
    frame_start: IntProperty(name="Start", default=1, min=1, max=MAX_TIMELINE_FRAME, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:StaticOpItem.frame_end
    frame_end: IntProperty(name="End", default=60, min=1, max=MAX_TIMELINE_FRAME, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:StaticOpItem.transition
    transition: EnumProperty(
        name="Transition",
        items=[
            ("LINEAR", "Linear", "Linear interpolation"),
            ("SMOOTH", "Smooth", "Smoothstep interpolation"),
        ],
        default="LINEAR",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore


class IntersectionAllowanceObject(PropertyGroup):
    """One object an intersection allowance is narrowed to.

    Each of the three group-level allowances carries its own collection of
    these, naming the subset of the group's assigned objects the allowance
    reaches while its "Apply to All Objects" box is off. The collections are
    separate because the allowances are: an object can be shipped tangled in
    itself without any of its neighbors being tangled in it.

    An entry is an object REFERENCE, so it stores the uuid and keeps the name
    only for display, exactly as AssignedObject and PinVertexGroupItem do.
    Every path that ends an object's membership drops its entry here too
    (`cleanup_group_references_for_object`), so an entry naming a
    non-member is not a state the add-on produces. The list is still drawn
    and encoded defensively against one: it is marked in the panel and
    reaches no object at encode time, which is also how an entry for an
    object the user has excluded from the simulation behaves.
    """

    # [feature] prop:IntersectionAllowanceObject.name
    name: StringProperty()  # pyright: ignore
    # [feature] prop:IntersectionAllowanceObject.uuid
    uuid: StringProperty()  # pyright: ignore


class ForceFieldGroupRef(PropertyGroup):
    """One object group a force field source is narrowed to.

    A REFERENCE by the group's uuid, with the name kept only for display. A
    reference whose group was deleted, or became Static, is not dropped
    silently: the panel marks it and Transfer refuses it by name.
    """

    # [feature] prop:ForceFieldGroupRef.name
    name: StringProperty()  # pyright: ignore
    # [feature] prop:ForceFieldGroupRef.uuid
    uuid: StringProperty()  # pyright: ignore


class ForceFieldTarget(PropertyGroup):
    """Which object groups one force field object reaches.

    Keyed by the field object's uuid. A field object with no entry reaches
    every group; an entry exists once the artist narrows it, and keeps its
    list while "Apply to All Groups" is toggled back on, so turning the box
    off again restores the choice.
    """

    # [feature] prop:ForceFieldTarget.source_uuid
    source_uuid: StringProperty()  # pyright: ignore
    # [feature] prop:ForceFieldTarget.source_name
    source_name: StringProperty()  # pyright: ignore
    # [feature] prop:ForceFieldTarget.apply_all
    apply_all: BoolProperty(
        name="Apply to All Groups",
        default=True,
        description="Push every simulated group; turn off to choose the groups",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:ForceFieldTarget.groups
    groups: CollectionProperty(type=ForceFieldGroupRef, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:ForceFieldTarget.groups_index
    groups_index: IntProperty(default=-1, options=NOT_ANIMATABLE)  # pyright: ignore


class AssignedObject(PropertyGroup):
    # [feature] prop:AssignedObject.name
    name: StringProperty()  # pyright: ignore
    # [feature] prop:AssignedObject.uuid
    uuid: StringProperty()  # pyright: ignore

    def update_included(self, context):
        """Update overlays when included state changes"""
        from ..ui.dynamics.overlay import apply_object_overlays

        apply_object_overlays()

    # [feature] prop:AssignedObject.included
    included: BoolProperty(
        name="Include",
        default=True,
        description="Include this object in the simulation",
        update=update_included,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:AssignedObject.velocity_keyframes
    velocity_keyframes: CollectionProperty(type=VelocityKeyframe)  # pyright: ignore
    # [feature] prop:AssignedObject.velocity_keyframes_index
    velocity_keyframes_index: IntProperty(default=0, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:AssignedObject.collision_windows
    collision_windows: CollectionProperty(type=CollisionWindowEntry)  # pyright: ignore
    # [feature] prop:AssignedObject.collision_windows_index
    collision_windows_index: IntProperty(default=0, options=NOT_ANIMATABLE)  # pyright: ignore
    # PDRD hinge joint (per object): pin the body and lock its rotation to a
    # single principal (PCA) axis. Per-object because one PDRD group can hold
    # several bodies (e.g. a gear train), each on its own axle.
    # [feature] prop:AssignedObject.pdrd_hinge_enable
    pdrd_hinge_enable: BoolProperty(
        name="Hinge",
        default=False,
        description=(
            "Pin this PDRD body and lock its rotation to a single principal "
            "axis (a hinge / pin joint). Build gears by hinging each gear to "
            "its axle and letting tooth contact transmit the torque"
        ),
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:AssignedObject.pdrd_hinge_axis
    pdrd_hinge_axis: EnumProperty(
        name="Axle",
        items=[
            ("0", "Principal Axis 1", "Spin about the largest-extent principal axis of the rest shape"),
            ("1", "Principal Axis 2", "Spin about the middle-extent principal axis of the rest shape"),
            ("2", "Principal Axis 3", "Spin about the smallest-extent principal axis (the usual axle for a flat gear or disk)"),
        ],
        default="2",
        description="Which principal (PCA) axis of the rest shape is the free hinge axle, like Blender's torque-axis dropdown",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Lock Translation (per object): restricts this object's mass-weighted
    # center of mass to the fixed world-space line through its initial
    # position along `lock_translation_axis`; rotation and deformation stay
    # free. Available on every dynamic type (SOLID, SHELL, ROD, PDRD, SAND),
    # so it lives on AssignedObject rather than a per-type group field, same
    # as the PDRD hinge above. The encoder rejects a zero axis when enabled
    # (see `_encode_lock_translation_axis`); the UI also warns inline so a
    # scene never reaches build time with a silently-disabled lock.
    #
    # Credit: Axis locks were requested by SuvrangshuBarua (GitHub issue #74).
    # [feature] prop:AssignedObject.lock_translation_enable
    lock_translation_enable: BoolProperty(
        name="Lock Translation",
        default=False,
        description=(
            "Constrain this object's mass-weighted center of mass to a "
            "fixed world-space line through its initial position. Rotation "
            "and deformation stay free"
        ),
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Lock Translation "all axes" mode: with `lock_translation_enable` set,
    # this pins the center of mass to its initial POINT instead of letting it
    # slide along `lock_translation_axis`, three constraint rows instead of
    # two. The axis then has nothing left to say, so the encoder omits it
    # from the payload entirely: the solver reads the MODE, not the axis, as
    # the enable bit, and scene build asserts that an all-axes record carries
    # an exactly zero axis. Unchecked (the default) is the line lock, so a
    # scene authored without this flag is unchanged.
    # [feature] prop:AssignedObject.lock_translation_all
    lock_translation_all: BoolProperty(
        name="Lock All Translations",
        default=False,
        description=(
            "Pin this object's mass-weighted center of mass to its initial "
            "position instead of letting it slide along the Translation "
            "Axis. The axis is ignored while this is on. Rotation and "
            "deformation stay free"
        ),
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:AssignedObject.lock_translation_axis
    lock_translation_axis: FloatVectorProperty(
        name="Translation Axis",
        subtype="XYZ",
        default=(1.0, 0.0, 0.0),
        description=(
            "World-space direction of the line the center of mass is "
            "allowed to move along. Normalized by the encoder; only the "
            "direction matters, not the magnitude. Must be non-zero"
        ),
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Lock Rotation (per object): restricts this object's mass-weighted
    # best-fit rigid rotation to rotation about `lock_rotation_axis` only;
    # translation and deformation stay free. Coexists independently with
    # Lock Translation above: either, both, or neither may be enabled on
    # the same object. Available on every dynamic type (SOLID, SHELL,
    # ROD, PDRD, SAND), so it lives on AssignedObject alongside Lock
    # Translation. The encoder rejects a zero axis when enabled (see
    # `_encode_lock_rotation_axis`); the UI also warns inline so a scene
    # never reaches build time with a silently-disabled lock.
    # [feature] prop:AssignedObject.lock_rotation_enable
    lock_rotation_enable: BoolProperty(
        name="Lock Rotation",
        default=False,
        description=(
            "Restrict this object's mass-weighted best-fit rigid rotation "
            "to rotation about a fixed world-space axis. Translation and "
            "deformation stay free"
        ),
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Lock Rotation "all axes" mode: with `lock_rotation_enable` set, this
    # forbids net rotation about EVERY axis, three constraint rows, so
    # neither `lock_rotation_axis` nor `lock_rotation_prohibit_axis` below
    # has anything left to say and the encoder omits both for such an
    # object. As with `lock_translation_all` the mode carries the enable
    # bit, not the axis. Unchecked (the default) leaves the two per-axis
    # modes exactly as they are. Only the aggregate rotation is removed:
    # translation and deformation stay free either way.
    #
    # Credit: SuvrangshuBarua asked to disallow rotation entirely (GitHub
    # issue #139).
    # [feature] prop:AssignedObject.lock_rotation_all
    lock_rotation_all: BoolProperty(
        name="Lock All Rotations",
        default=False,
        description=(
            "Forbid this object's mass-weighted best-fit rigid rotation "
            "about every axis, not just about the Rotation Axis. The axis "
            "and its Prohibit Rotation on Axis mode are ignored while this "
            "is on. Translation and deformation stay free"
        ),
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:AssignedObject.lock_rotation_axis
    lock_rotation_axis: FloatVectorProperty(
        name="Rotation Axis",
        subtype="XYZ",
        default=(1.0, 0.0, 0.0),
        description=(
            "World-space direction of the axis the object is allowed to "
            "rotate about (or, with Prohibit Rotation on Axis, the axis "
            "the object is forbidden to rotate about). Normalized by the "
            "encoder; only the direction matters, not the magnitude. "
            "Must be non-zero"
        ),
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Lock Rotation mode switch: unchecked (default) keeps the axis a
    # WHITELIST (only rotation about `lock_rotation_axis` is allowed, the
    # behavior above); checked flips it to a BLACKLIST (rotation about
    # `lock_rotation_axis` is forbidden, and the whole perpendicular
    # rotation plane stays free instead of just the single allowed axis).
    # Only meaningful while `lock_rotation_enable` is set; the encoder
    # still writes it whenever Lock Rotation is enabled, independent of
    # this flag's value, so a scene can flip modes without touching the
    # axis.
    # [feature] prop:AssignedObject.lock_rotation_prohibit_axis
    lock_rotation_prohibit_axis: BoolProperty(
        name="Prohibit Rotation on Axis",
        default=False,
        description=(
            "Unchecked: only rotation about the Rotation Axis is allowed "
            "(the axis is the sole rotational freedom). Checked: rotation "
            "about the Rotation Axis is forbidden instead, and the "
            "perpendicular rotation plane stays free"
        ),
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Per-object bending reference rest angle (SHELL and ROD). When enabled
    # with a valid reference set, this object's bending rest angle is computed
    # from reference geometry instead of from its own initial pose. This
    # overrides the group's Rest Angle source for just this object.
    #
    # ``bend_ref_source`` picks where the reference geometry comes from:
    # another object (a topological copy whose vertices were moved, e.g. by a
    # modifier or geometry nodes), or one of this object's own shape keys. The
    # reference object is stored by UUID so it survives renames;
    # ``bend_ref_name`` is kept only as a fallback display label. A shape key
    # is stored by name, as Blender's own shape-key references are.
    # [feature] prop:AssignedObject.bend_ref_source
    bend_ref_source: EnumProperty(
        name="Reference Source",
        items=[
            (
                "OBJECT", "Reference Object",
                "Take the rest angle from another object, a topological copy "
                "of this one whose vertices were moved",
                "OBJECT_DATA", 0,
            ),
            (
                "SHAPE_KEY", "Shape Key",
                "Take the rest angle from one of this object's own shape "
                "keys, read as the key's stored shape (independent of its "
                "Value slider, before modifiers)",
                "SHAPEKEY_DATA", 1,
            ),
            (
                "SHAPE_KEY_MIX", "Shape Key Mix (Animated)",
                "Take the rest angle from this object's whole shape-key mix as "
                "Blender plays it (every key's Value, before modifiers). When "
                "the mix is animated, the rest angle follows it through the "
                "simulation",
                "ACTION", 2,
            ),
        ],
        default="OBJECT",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:AssignedObject.bend_ref_uuid
    bend_ref_uuid: StringProperty(default="")  # pyright: ignore
    # [feature] prop:AssignedObject.bend_ref_name
    bend_ref_name: StringProperty(default="")  # pyright: ignore
    # [feature] prop:AssignedObject.bend_ref_shape_key
    bend_ref_shape_key: StringProperty(
        name="Shape Key",
        default="",
        description=(
            "Shape key of this object whose stored shape gives the bending "
            "rest angle"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Per-object elastic rest shape (SHELL). ``SHAPE_KEY_MIX`` makes the
    # object's stretch rest shape follow its own shape-key mix as Blender
    # plays it, through the whole simulation and with no pin: the body stays
    # dynamic and settles toward the mix. The bending rest angle is separate
    # (``bend_ref_source``). Numeric IDs are explicit so a later item cannot
    # remap a saved file.
    # [feature] prop:AssignedObject.rest_shape_source
    rest_shape_source: EnumProperty(
        name="Rest Shape",
        items=[
            (
                "INITIAL", "Starting Pose",
                "The object rests in the shape it starts the simulation in",
                "MESH_DATA", 0,
            ),
            (
                "SHAPE_KEY_MIX", "Shape Key Mix (Animated)",
                "The object rests in its shape-key mix as Blender plays it "
                "(every key's Value, before modifiers). When the mix is "
                "animated, the rest shape follows it through the simulation "
                "and the object settles toward it, with no pin",
                "ACTION", 1,
            ),
        ],
        default="INITIAL",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:AssignedObject.static_ops
    static_ops: CollectionProperty(type=StaticOpItem)  # pyright: ignore
    # [feature] prop:AssignedObject.static_ops_index
    static_ops_index: IntProperty(default=-1, options={"HIDDEN"})  # pyright: ignore

    # Per-object tetrahedralizer config (SOLID only; ignored otherwise).
    # The backend picker and its knobs live on the object, not the group,
    # so each SOLID mesh in a group can choose fTetWild or TetGen and its
    # own overrides (mirrors the per-object Velocity Overwrite surface).
    #
    # Numeric IDs are explicit: Blender stores EnumProperty values as the
    # item's integer when none is given, so renaming/reordering items
    # would silently remap the backend on existing .blend files.
    # [feature] prop:AssignedObject.tet_backend
    tet_backend: EnumProperty(
        name="Tetrahedralizer",
        items=[
            (
                "FTETWILD", "fTetWild",
                "Tolerant remesher: handles open, cracked, or non-manifold "
                "input, but resamples the surface so input vertices are "
                "reconstructed through a surface map",
                0,
            ),
            (
                "TETGEN", "TetGen",
                "Preserves the input surface exactly (1-1 vertex map); "
                "requires a clean, closed, manifold mesh",
                1,
            ),
        ],
        default="FTETWILD",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # fTetWild per-field overrides. Each value is forwarded to pytetwild
    # only when its override flag is on; with none set, fTetWild defaults
    # apply.
    # [feature] prop:AssignedObject.ftetwild_override_edge_length_fac
    ftetwild_override_edge_length_fac: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:AssignedObject.ftetwild_edge_length_fac
    ftetwild_edge_length_fac: FloatProperty(
        name="Edge Length Factor",
        default=0.05, min=1e-4, max=1.0, precision=4,
        description="Ideal tet edge length as fraction of bbox diagonal (fTetWild -l)",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:AssignedObject.ftetwild_override_epsilon
    ftetwild_override_epsilon: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:AssignedObject.ftetwild_epsilon
    ftetwild_epsilon: FloatProperty(
        name="Epsilon",
        default=1e-3, min=1e-6, max=1.0, precision=6,
        description="Envelope size as fraction of bbox diagonal (fTetWild -e)",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:AssignedObject.ftetwild_override_stop_energy
    ftetwild_override_stop_energy: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:AssignedObject.ftetwild_stop_energy
    ftetwild_stop_energy: FloatProperty(
        name="Stop Energy",
        default=10.0, min=3.0, max=1000.0,
        description="AMIPS energy threshold; larger = faster, lower quality",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:AssignedObject.ftetwild_override_num_opt_iter
    ftetwild_override_num_opt_iter: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:AssignedObject.ftetwild_num_opt_iter
    ftetwild_num_opt_iter: IntProperty(
        name="Max Opt Iterations",
        default=80, min=1, max=1000,
        description="Maximum fTetWild optimization passes",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:AssignedObject.ftetwild_override_optimize
    ftetwild_override_optimize: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:AssignedObject.ftetwild_optimize
    ftetwild_optimize: BoolProperty(
        name="Optimize", default=True,
        description="Improve cell quality (slower)",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:AssignedObject.ftetwild_override_simplify
    ftetwild_override_simplify: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:AssignedObject.ftetwild_simplify
    ftetwild_simplify: BoolProperty(
        name="Simplify Input", default=True,
        description="Simplify the input surface before tetrahedralization",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:AssignedObject.ftetwild_override_coarsen
    ftetwild_override_coarsen: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:AssignedObject.ftetwild_coarsen
    ftetwild_coarsen: BoolProperty(
        name="Coarsen Output", default=False,
        description="Coarsen output while preserving quality",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # TetGen per-field overrides. The surface is always preserved (nobisect
    # / -Y); these only tune the interior refinement.
    # [feature] prop:AssignedObject.tetgen_override_min_ratio
    tetgen_override_min_ratio: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:AssignedObject.tetgen_min_ratio
    tetgen_min_ratio: FloatProperty(
        name="Min Radius-Edge Ratio",
        default=2.0, min=1.0, soft_max=5.0, precision=2,
        description=(
            "TetGen quality bound (-q): smaller forces rounder cells via "
            "more interior Steiner points. The input surface is never "
            "touched. TetGen adds at most 100000 interior points, and a "
            "build that needs more is refused"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:AssignedObject.tetgen_override_max_volume
    tetgen_override_max_volume: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:AssignedObject.tetgen_max_volume
    tetgen_max_volume: FloatProperty(
        name="Max Tet Volume",
        default=0.0, min=0.0, precision=6,
        description=(
            "TetGen maximum tetrahedron volume (-a), in object units; caps "
            "interior cell size for a finer mesh. 0 leaves it uncapped. "
            "TetGen adds at most 100000 interior points, and a build that "
            "needs more is refused"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore


class PinOperation(PropertyGroup):

    def _on_overlay_changed(self, context):
        from ..models.groups import invalidate_overlays
        invalidate_overlays()

    # [feature] prop:PinOperation.show_overlay
    show_overlay: BoolProperty(
        name="Show Overlay",
        default=False,
        description="Show operation preview in viewport",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Numeric IDs are explicit because Blender's EnumProperty stores values
    # as integers when no number is given; auto-numbering by list order means
    # removing or reordering an item silently renames every saved op in
    # existing .blend files. Slot 0 is reserved for the legacy EMBEDDED_MOVE
    # op so files saved before that variant was retired keep decoding their
    # remaining ops to the right identifier. Filter `EMBEDDED_MOVE` out at
    # the encoder; never offer it from the Add menu.
    # [feature] prop:PinOperation.op_type
    op_type: EnumProperty(
        name="Type",
        items=[
            ("EMBEDDED_MOVE", "Embedded Move", "The pin's keyframed or captured motion, added by Make Keyframe or Capture Deformation", "NONE", 0),
            ("MOVE_BY", "Move By", "Move by delta over time range", "NONE", 1),
            ("SPIN", "Spin", "Rotate around axis", "NONE", 2),
            ("SCALE", "Scale", "Scale from center", "NONE", 3),
            ("TORQUE", "Torque", "Apply rotational force around PCA axis", "NONE", 4),
        ],
        default="MOVE_BY",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Move By params
    # [feature] prop:PinOperation.delta
    delta: FloatVectorProperty(name="Delta (m)", subtype="XYZ", default=(0, 0, 0), update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # Spin params
    # [feature] prop:PinOperation.spin_axis
    spin_axis: FloatVectorProperty(name="Axis", subtype="XYZ", default=(1, 0, 0), update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:PinOperation.spin_angular_velocity
    spin_angular_velocity: FloatProperty(name="Angular Velocity (\u00b0/s)", default=360.0, description="Degrees per second", update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:PinOperation.spin_flip
    spin_flip: BoolProperty(name="Flip Direction", default=False, description="Reverse the spin rotation direction", update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:PinOperation.spin_center
    spin_center: FloatVectorProperty(
        name="Center", subtype="XYZ", default=(0, 0, 0),
        description=(
            "Spin center as a world position, used when Center is Fixed. "
            "Pick from Selected writes the world-space centroid of the "
            "selected vertices here"
        ),
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:PinOperation.spin_center_mode
    spin_center_mode: EnumProperty(
        name="Center",
        items=[
            ("CENTROID", "Centroid", "Center of the pinned vertices, computed once at Transfer"),
            ("ABSOLUTE", "Fixed", "Rotate about a fixed world position, entered in Center"),
            ("MAX_TOWARDS", "Max Towards", "Centroid of vertices furthest in a direction"),
            ("VERTEX", "Vertex", "Use a single vertex picked in Edit Mode"),
        ],
        default="CENTROID",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:PinOperation.spin_center_vertex
    spin_center_vertex: IntProperty(name="Vertex Index", default=-1, description="Vertex index for center", update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:PinOperation.show_vertex_spin
    show_vertex_spin: BoolProperty(
        name="Show Vertex",
        default=False,
        description="Highlight the center vertex in the viewport",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:PinOperation.spin_center_direction
    spin_center_direction: FloatVectorProperty(
        name="Direction", subtype="XYZ", default=(0, 0, -1),
        description="Direction to select vertices furthest towards",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:PinOperation.show_max_towards_spin
    show_max_towards_spin: BoolProperty(
        name="Show Max Towards",
        default=False,
        description="Visualize selected vertices and direction",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Scale params
    # [feature] prop:PinOperation.scale_factor
    scale_factor: FloatProperty(name="Factor", default=1.0, min=0.01, update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:PinOperation.scale_center
    scale_center: FloatVectorProperty(
        name="Center", subtype="XYZ", default=(0, 0, 0),
        description=(
            "Scale center as a world position, used when Center is Fixed. "
            "Pick from Selected writes the world-space centroid of the "
            "selected vertices here"
        ),
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:PinOperation.scale_center_mode
    scale_center_mode: EnumProperty(
        name="Center",
        items=[
            ("CENTROID", "Centroid", "Center of the pinned vertices, computed once at Transfer"),
            ("ABSOLUTE", "Fixed", "Scale about a fixed world position, entered in Center"),
            ("MAX_TOWARDS", "Max Towards", "Centroid of vertices furthest in a direction"),
            ("VERTEX", "Vertex", "Use a single vertex picked in Edit Mode"),
        ],
        default="CENTROID",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:PinOperation.scale_center_vertex
    scale_center_vertex: IntProperty(name="Vertex Index", default=-1, description="Vertex index for center", update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:PinOperation.show_vertex_scale
    show_vertex_scale: BoolProperty(
        name="Show Vertex",
        default=False,
        description="Highlight the center vertex in the viewport",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:PinOperation.scale_center_direction
    scale_center_direction: FloatVectorProperty(
        name="Direction", subtype="XYZ", default=(0, 0, -1),
        description="Direction to select vertices furthest towards",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:PinOperation.show_max_towards_scale
    show_max_towards_scale: BoolProperty(
        name="Show Max Towards",
        default=False,
        description="Visualize selected vertices and direction",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Torque params
    # [feature] prop:PinOperation.torque_axis_component
    torque_axis_component: EnumProperty(
        name="Axis",
        items=[
            ("PC1", "1st Component", "Major principal axis (greatest spread)"),
            ("PC2", "2nd Component", "Middle principal axis"),
            ("PC3", "3rd Component", "Minor principal axis (least spread, often surface normal)"),
        ],
        default="PC3",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:PinOperation.torque_magnitude
    torque_magnitude: FloatProperty(name="Magnitude (N\u00b7m)", default=1.0, description="Torque in Newton-metres", update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:PinOperation.torque_flip
    torque_flip: BoolProperty(name="Flip Direction", default=False, description="Reverse the torque rotation direction", update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # Common time range (in frames)
    # [feature] prop:PinOperation.frame_start
    frame_start: IntProperty(name="Start", default=1, min=1, max=MAX_TIMELINE_FRAME, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:PinOperation.frame_end
    frame_end: IntProperty(name="End", default=60, min=1, max=MAX_TIMELINE_FRAME, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:PinOperation.transition
    transition: EnumProperty(
        name="Transition",
        items=[
            ("LINEAR", "Linear", "Linear interpolation"),
            ("SMOOTH", "Smooth", "Smoothstep interpolation"),
        ],
        default="LINEAR",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore


class MaterialMapSample(PropertyGroup):
    """One later weight source for a spatial material map.

    The map's own source is the weights at the start frame; every sample names
    a different source reached at its own frame. Between two consecutive
    samples the weights are the linear interpolation of the two, so a constant
    hold is two samples naming one source.
    """

    # [feature] prop:MaterialMapSample.frame
    frame: IntProperty(
        name="Frame",
        default=1,
        min=1,
        max=MAX_TIMELINE_FRAME,
        description="Frame at which the weights are exactly this source",
        options=set(),
    )  # pyright: ignore
    # [feature] prop:MaterialMapSample.source_type
    source_type: EnumProperty(
        name="Source",
        items=SOURCE_TYPE_ITEMS,
        default="VERTEX_GROUP",
        description="Where this sample's per-vertex weights come from",
        options=set(),
    )  # pyright: ignore
    # Empty until a source is named; a source the panel could not show is
    # refused, as the MCP tools refuse it.
    # [feature] prop:MaterialMapSample.source_name
    source_name: display_name_property(  # pyright: ignore
        "The source name", allow_empty=True, key="source_name",
        name="Name",
        description="Vertex group or attribute holding this sample's weights",
        options=set(),
    )


class MaterialMapItem(PropertyGroup):
    """One spatial material map on a dynamics group.

    A map varies one parameter across the surface: the effective value at a
    vertex is ``lerp(base, target, weight)``, with ``base`` the group's own
    slider. Weight 0 therefore reproduces the unmapped result exactly, which is
    what keeps the calibrated presets meaningful and is why the blend runs base
    to target rather than between a minimum and a maximum.

    Each element takes the MEAN of its own vertices' weights. A coefficient
    varying inside an element would stop the force being the gradient of any
    energy, so the reduction happens before the values leave the addon.
    """

    # Explicit numeric ids, permanently assigned in models/material_maps.py:
    # this PropertyGroup is SAVED, and Blender stores an enum's number rather
    # than its identifier, so an implicit ordering would repoint every saved map
    # the moment an entry is inserted.
    # [feature] prop:MaterialMapItem.parameter
    parameter: EnumProperty(
        name="Parameter",
        items=_material_map_items(),
        description="Material parameter this map varies across the surface",
        options=set(),
    )  # pyright: ignore
    # [feature] prop:MaterialMapItem.source_type
    source_type: EnumProperty(
        name="Source",
        items=SOURCE_TYPE_ITEMS,
        default="VERTEX_GROUP",
        description=(
            "Where the per-vertex weights come from. A vertex group is what "
            "weight paint writes; a float attribute is read off the evaluated "
            "mesh, which is where Geometry Nodes writes one. Hair Curves have "
            "no vertex groups and read a point attribute"
        ),
        options=set(),
    )  # pyright: ignore
    # Empty until a source is named; a source the panel could not show is
    # refused, as the MCP tools refuse it.
    # [feature] prop:MaterialMapItem.source_name
    source_name: display_name_property(  # pyright: ignore
        "The source name", allow_empty=True, key="source_name",
        name="Name",
        description="Vertex group or attribute holding the weights",
        options=set(),
    )
    # [feature] prop:MaterialMapItem.target_value
    target_value: FloatProperty(
        name="Target",
        default=0.0,
        # Every mappable material parameter is non-negative. Soft rather than
        # hard so a typed value is still reported by the encoder, which names
        # the group and the parameter, rather than being silently clamped.
        soft_min=0.0,
        description="Value reached where the weight is 1. The group's own slider is the value at weight 0",
        options=set(),
    )  # pyright: ignore
    # [feature] prop:MaterialMapItem.enabled
    enabled: BoolProperty(
        name="Enable",
        default=True,
        description="Include this map in the simulation",
        options=set(),
    )  # pyright: ignore
    # [feature] prop:MaterialMapItem.samples
    samples: CollectionProperty(
        type=MaterialMapSample,
        options=set(),
    )  # pyright: ignore
    # [feature] prop:MaterialMapItem.samples_index
    samples_index: IntProperty(default=0, options={"HIDDEN"})  # pyright: ignore


class PinVertexGroupItem(PropertyGroup):

    def _invalidate_pin_overlay(self, context):
        from ..models.groups import invalidate_overlays
        invalidate_overlays()

    # [feature] prop:PinVertexGroupItem.name
    name: StringProperty()  # pyright: ignore  # [ObjectName][VertexGroupName]
    # [feature] prop:PinVertexGroupItem.object_uuid
    object_uuid: StringProperty()  # pyright: ignore
    # [feature] prop:PinVertexGroupItem.vg_hash
    vg_hash: StringProperty()  # pyright: ignore  # 64-bit content hash of VG vertex indices
    # [feature] prop:PinVertexGroupItem.show_overlay
    show_overlay: BoolProperty(
        name="Show",
        default=True,
        description="Show this pin's vertices as overlay circles in the viewport",
        update=_invalidate_pin_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:PinVertexGroupItem.use_pin_duration
    use_pin_duration: BoolProperty(
        name="Duration",
        default=False,
        description="Limit how long this pin is active",
        update=_invalidate_pin_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:PinVertexGroupItem.pin_duration
    pin_duration: IntProperty(
        name="Active For",
        default=60,
        min=1,
        description="Number of frames this pin is active for",
        update=_invalidate_pin_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:PinVertexGroupItem.use_pull
    use_pull: BoolProperty(
        name="Pull",
        default=False,
        description="Use pull force instead of hard constraint",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Credit: Armature-driven soft bodies that stay soft were requested by
    # ilisho (GitHub issue #55).
    # [feature] prop:PinVertexGroupItem.pull_strength
    pull_strength: FloatProperty(
        name="Strength",
        default=1.0,
        min=0.0,
        soft_max=1000.0,
        precision=2,
        description=(
            "Pull force strength (0=no pull, 1=default). A Hair Curves pin "
            "stored as a float point attribute pulls each point with this "
            "strength times the point's weight"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:PinVertexGroupItem.fix_weight_threshold
    fix_weight_threshold: FloatProperty(
        name="Fix Weight Threshold",
        default=0.5,
        min=0.0,
        max=1.0,
        soft_min=0.0,
        soft_max=1.0,
        precision=3,
        description=(
            "SOLID hard pin only: tet vertices whose diffused pin weight "
            "reaches this threshold are held as hard kinematic fixes; "
            "lower-weight vertices stay soft-pulled. Lower it toward 0 to "
            "hold more of the pinned surface region rigidly, raise it to "
            "soften the skirt. Interior vertices stay soft-pulled, giving the "
            "body a rigid shell and a compliant core. No effect on pull pins "
            "or non-SOLID groups"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:PinVertexGroupItem.operations
    operations: CollectionProperty(type=PinOperation)  # pyright: ignore
    # [feature] prop:PinVertexGroupItem.operations_index
    operations_index: IntProperty(default=-1, options=NOT_ANIMATABLE)  # pyright: ignore
    # True after Capture Deformation has written a ``_pindeform.pc2``
    # cache for this pin. Source of truth for the UIList label
    # ("(Captured)" suffix), the Capture/Clear button enabled state,
    # and the encoder's PC2-wins branch. Reconciled against on-disk
    # cache presence on file load via a load_post handler.
    # [feature] prop:PinVertexGroupItem.has_captured_anim
    has_captured_anim: BoolProperty(default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # Cached result of the O(N) full-pin coverage check
    # (``pin_covers_all_vertices``), refreshed on demand by the Refresh button
    # next to the rest-pose toggle rather than recomputed on every panel
    # redraw. ``full_pin_checked`` stays False until the user clicks Refresh;
    # once True, ``full_pin_cached`` holds whether the pin's vertex group
    # covered every vertex of the mesh. The cache can go stale if the group is
    # edited afterward (re-click Refresh to update it); the encoder
    # independently re-verifies coverage at encode time, so a stale UI cache
    # only gates the toggle's editability and never changes sim behavior.
    # [feature] prop:PinVertexGroupItem.full_pin_checked
    full_pin_checked: BoolProperty(default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [feature] prop:PinVertexGroupItem.full_pin_cached
    full_pin_cached: BoolProperty(default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # User opt-in, drawn under "Capture Deformation" for SOLID pins. When
    # checked, a captured deformation also drives a time-varying rest pose (the
    # encoder sets ``rest_shape_track``) so the dynamic body settles into the
    # captured shape instead of straining against it. Requires a FULL pin
    # (every vertex in the group), so the whole captured mesh becomes the rest;
    # disabled for a partial pin. Off by default: the capture then only
    # pulls/fixes the pinned vertices and the rest pose stays the undeformed
    # shape.
    # [feature] prop:PinVertexGroupItem.track_rest_pose_deformation
    track_rest_pose_deformation: BoolProperty(
        name="Track Rest-Pose Deformation",
        default=False,
        description=(
            "Also drive a time-varying rest pose from the captured "
            "deformation, so the dynamic body settles into the captured shape "
            "instead of straining against it. Requires a SOLID pin that covers "
            "every vertex of the mesh (a full pin) with a captured deformation; "
            "disabled otherwise. When unchecked, the capture only pulls or "
            "fixes the pinned vertices and the rest pose is unchanged"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Per-pin opt-in, drawn next to Duration / Pull. Off by default, so a
    # scene that never touches it reports overlaps exactly as it does with no
    # pin flag set at all. It reaches the solver as the pin's
    # ``allow_intersection`` flag: the solver tolerates an overlap only for a
    # face or segment ALL of whose vertices are held by pins that set this, so
    # a pin covering part of a face changes nothing there.
    #
    # A new BoolProperty is new RNA, so Blender must be RESTARTED for it to
    # register; the addon's soft reload (the ``reload`` debug command) does not
    # pick it up.
    # [feature] prop:PinVertexGroupItem.allow_intersection
    allow_intersection: BoolProperty(
        name="Allow Intersections Here",
        default=False,
        description=(
            "Let the geometry this pin holds pass through whatever it meets, "
            "such as a cuff that starts inside the wrist it is pulled onto. "
            "Such pairs get no contact and are never reported. A face counts "
            "only where the pin holds every corner of it, a rod segment only "
            "where it holds both ends. One side is enough, so a partly pinned "
            "face also passes through geometry that is fully held"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
