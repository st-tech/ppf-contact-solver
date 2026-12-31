# File: state_types.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import math

from bpy.props import (  # pyright: ignore
    BoolProperty,
    CollectionProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import PropertyGroup, WindowManager  # pyright: ignore

# Every Blender frame a key, a window or a checkpoint sits on stops at the
# last frame a timeline holds: no solve reaches a later one, and the panel's
# own Add buttons take the current frame, which never passes it.
from ..core.limits import MAX_TIMELINE_FRAME
from ..i18n.text import iface_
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
    # [node] none: a record of what was fetched
    # [feature] prop:FetchedFrameItem.value
    value: IntProperty(name="Frame", default=0, options=NOT_ANIMATABLE)  # pyright: ignore
    # The project the frame was fetched from. Every entry of a scene's record
    # names the same one; empty in a record saved before it was kept.
    # [node] none: a record of what was fetched
    # [feature] prop:FetchedFrameItem.project
    project: StringProperty(name="Project Name", default="", options=NOT_ANIMATABLE)  # pyright: ignore
    # The run (the server's ``run_id``) the add-on knew the frames to be of
    # when the record last took a frame. Every entry names the same one;
    # empty when no run was named.
    # [node] none: a record of what was fetched
    # [feature] prop:FetchedFrameItem.run
    run: StringProperty(name="Run", default="", options=NOT_ANIMATABLE)  # pyright: ignore
    # The upload (the server's ``upload_id``) known when the record last took a
    # frame. A run keeps its name when another upload replaces the scene it ran
    # on, so the run alone cannot tell the two apart. Every entry names the
    # same one; empty when no upload was named.
    # [node] none: a record of what was fetched
    # [feature] prop:FetchedFrameItem.upload
    upload: StringProperty(name="Upload", default="", options=NOT_ANIMATABLE)  # pyright: ignore


class CheckpointFrameItem(PropertyGroup):
    """A single saved checkpoint for the Resume-From dialog UIList, as the
    Blender frame it saved."""

    # [node] action.resume_simulation_from
    # [feature] prop:CheckpointFrameItem.frame
    frame: IntProperty(name="Frame", default=0, options=NOT_ANIMATABLE)  # pyright: ignore


class SaveCheckpointFrameItem(PropertyGroup):
    """A user-requested frame at which the solver saves a resumable state.

    ``frame`` is the Blender 1-based frame the artist enters in the "Save
    Checkpoints" UIList. The encoder converts it to the solver's 0-based
    frame index before it ships to the backend.
    """

    # [node] checkpoints.frames
    # [feature] prop:SaveCheckpointFrameItem.frame
    frame: IntProperty(name="Frame", default=1, min=1, max=MAX_TIMELINE_FRAME, options=NOT_ANIMATABLE)  # pyright: ignore


def _get_seam_fold(self):
    from ..mesh_ops import seam_ops

    return math.radians(seam_ops.get_active_fold(self))


def _set_seam_fold(self, value):
    from ..mesh_ops import seam_ops

    # Stored with the seam, in degrees. Refused while a job reads the scene,
    # when the panel greys the field.
    seam_ops.set_active_fold(self, round(math.degrees(value), 3))


ALLOWANCE_ITEMS = (
    ("none", "None", "The seam allowances are left out: one layer on each side of the seam"),
    ("open", "Pressed Open", "Each allowance lies on its own piece: two layers on both sides, held by the seam's thread"),
    ("to_one_side", "To One Side", "Both allowances lie on one piece: three layers there, held by the seam's thread"),
    ("felled", "Felled", "Both allowances are folded in and stitched down twice on one piece: four layers there, held along both edges"),
)
ALLOWANCE_SIDES = (("a", "A", "The allowances lie on the first piece of the seam"),
                   ("b", "B", "The allowances lie on the second piece of the seam"))


def _allowance_enum(key, items, default):
    """``(get, set)`` of a choice stored with the selected seam."""
    names = [item[0] for item in items]

    def read(self):
        from ..mesh_ops import seam_ops

        return names.index(seam_ops.get_active_allowance(self).get(key, default))

    def write(self, value):
        from ..mesh_ops import seam_ops

        seam_ops.set_active_allowance(self, **{key: names[value]})

    return read, write


_get_allowance, _set_allowance = _allowance_enum("kind", ALLOWANCE_ITEMS, "none")
_get_allowance_on, _set_allowance_on = _allowance_enum("on", ALLOWANCE_SIDES, "a")


def _get_allowance_width(self):
    from ..core.seam_layers import WIDTH
    from ..mesh_ops import seam_ops

    return seam_ops.get_active_allowance(self).get("width", WIDTH)


def _set_allowance_width(self, value):
    from ..mesh_ops import seam_ops

    seam_ops.set_active_allowance(self, width=round(value, 6))


class MergePairItem(PropertyGroup):
    # [node] merge.a
    # [feature] prop:MergePairItem.object_a
    object_a: StringProperty(name="Object A", default="")  # pyright: ignore
    # [node] merge.b
    # [feature] prop:MergePairItem.object_b
    object_b: StringProperty(name="Object B", default="")  # pyright: ignore
    # [feature] prop:MergePairItem.object_a_uuid
    object_a_uuid: StringProperty()  # pyright: ignore
    # [feature] prop:MergePairItem.object_b_uuid
    object_b_uuid: StringProperty()  # pyright: ignore
    # [node] none: a record of what the snap stitched
    # [feature] prop:MergePairItem.cross_stitch_json
    cross_stitch_json: StringProperty(
        name="Cross Stitch JSON",
        default="",
        description="Explicit cross-object stitch data captured at snap time",
        options={"HIDDEN"},
    )  # pyright: ignore
    # [node] seam
    # [feature] prop:MergePairItem.seams_json
    seams_json: StringProperty(
        name="Seams JSON",
        default="",
        description=(
            "The tailored seams of this pair: runs of edges sewn to runs of "
            "edges. Their stitch rows are rebuilt from these on Re-snap"
        ),
        options={"HIDDEN"},
    )  # pyright: ignore
    # [node] none: which seam is selected in the panel list
    # [feature] prop:MergePairItem.seams_index
    seams_index: IntProperty(
        name="Active Seam", default=0, min=0,
        description="The seam selected in the list of this pair",
        options={"HIDDEN"},
    )  # pyright: ignore
    # [node] seam.fold_angle
    # [feature] prop:MergePairItem.seam_fold
    seam_fold: FloatProperty(
        name="Fold",
        subtype="ANGLE",
        get=_get_seam_fold,
        set=_set_seam_fold,
        min=-math.pi,
        max=math.pi,
        step=500,
        precision=1,
        description=(
            "The angle the seam rests at once it is closed. 0 is flat, 180 lays "
            "the pieces on each other. The arc in the viewport shows the side"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] seam.allowance
    # [feature] prop:MergePairItem.seam_allowance
    seam_allowance: EnumProperty(
        name="Seam Allowance",
        items=ALLOWANCE_ITEMS,
        get=_get_allowance,
        set=_set_allowance,
        description=(
            "How the cloth beyond the seam lies. The simulation makes the strip "
            "along the seam as stiff as its layers together are. It is the "
            "stiffness of the layers, not a flap that hangs or lifts"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] seam.allowance_width
    # [feature] prop:MergePairItem.seam_allowance_width
    seam_allowance_width: FloatProperty(
        name="Allowance Width",
        get=_get_allowance_width,
        set=_set_allowance_width,
        min=0.001,
        soft_max=0.05,
        max=1.0,
        unit="LENGTH",
        precision=3,
        step=0.1,
        description="How far the layers reach from the seam",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] seam.allowance_on
    # [feature] prop:MergePairItem.seam_allowance_on
    seam_allowance_on: EnumProperty(
        name="Allowance Side",
        items=ALLOWANCE_SIDES,
        get=_get_allowance_on,
        set=_set_allowance_on,
        description="The piece the allowances lie on",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] merge.stitch_stiffness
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
    # [node] merge.weld
    # [feature] prop:MergePairItem.weld
    weld: BoolProperty(
        name="Weld",
        default=False,
        description=(
            "Make the seam act like the cloth around it. A snapped pair becomes "
            "one mesh: both sides need matching vertices, and click Re-snap. A "
            "sewn pair keeps its stitch and also resists folding once closed"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] merge.show_stitch
    # [feature] prop:MergePairItem.show_stitch
    show_stitch: BoolProperty(
        name="Show Stitch",
        default=True,
        description="Show stitch visualization for this merge pair",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore


class TackItem(PropertyGroup):
    """Two pieces of cloth held together at one spot."""

    # [node] tack.a
    # [feature] prop:TackItem.object_a
    object_a: StringProperty(name="Object A")  # pyright: ignore
    # [node] tack.b
    # [feature] prop:TackItem.object_b
    object_b: StringProperty(name="Object B")  # pyright: ignore
    # [node] tack.a
    # [feature] prop:TackItem.object_a_uuid
    object_a_uuid: StringProperty()  # pyright: ignore
    # [node] tack.b
    # [feature] prop:TackItem.object_b_uuid
    object_b_uuid: StringProperty()  # pyright: ignore
    # [node] tack.at_a
    # [feature] prop:TackItem.point_a
    point_a: FloatVectorProperty(
        name="Place on A", size=2, precision=4, description="The spot on the flat pattern of the first piece",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] tack.at_b
    # [feature] prop:TackItem.point_b
    point_b: FloatVectorProperty(
        name="Place on B", size=2, precision=4, description="The spot on the flat pattern of the second piece",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] tack.radius
    # [feature] prop:TackItem.radius
    radius: FloatProperty(
        name="Radius", default=0.010, min=0.0005, soft_max=0.05, max=1.0, subtype="DISTANCE", precision=4, step=0.1,
        description="Radius of the disc of cloth the hold is spread over", update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] tack.distance
    # [feature] prop:TackItem.distance
    distance: FloatProperty(
        name="Distance", default=0.004, min=0.0001, soft_max=0.02, max=1.0, subtype="DISTANCE", precision=4, step=0.1,
        description="How far apart the two pieces are held, as by the shank of a button", update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] tack.strength
    # [feature] prop:TackItem.strength
    strength: FloatProperty(
        name="Strength", default=4.0, min=0.0, soft_max=100.0, precision=2,
        description="How hard the tack holds, over the whole disc", update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore


class DynParamKeyframe(PropertyGroup):
    """A single keyframe for a dynamic scene parameter."""

    # [node] keyframes.keys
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
    # [node] dynamic_parameter.gravity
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
    # [node] dynamic_parameter.wind_direction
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
    # [node] dynamic_parameter.wind_strength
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
    # [node] dynamic_parameter.value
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
    # [node] keyframes.interpolation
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

    # [node] dynamic_parameter.param_type
    # [feature] prop:DynParamItem.param_type
    param_type: EnumProperty(
        name="Parameter",
        items=[
            ("GRAVITY", "Gravity", "Dynamic gravity"),
            ("WIND", "Wind", "Dynamic wind"),
            ("AIR_DENSITY", "Air Drag", "Dynamic air drag"),
            ("AIR_FRICTION", "Air Friction", "Dynamic air friction"),
            ("VERTEX_AIR_DAMP", "Vertex Air Damping", "Dynamic vertex air damping"),
            ("STEP_SIZE", "Step Size", "Dynamic step size"),
        ],
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] keyframes
    # [feature] prop:DynParamItem.keyframes
    keyframes: CollectionProperty(type=DynParamKeyframe)  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:DynParamItem.keyframes_index
    keyframes_index: IntProperty(
        name="Selected Keyframe",
        description="The row picked in the list. Click a row to pick it",
        default=0, options=NOT_ANIMATABLE,
    )  # pyright: ignore


class InvisibleColliderKeyframe(PropertyGroup):
    """A single keyframe for an invisible collider."""

    # [node] keyframes.keys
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
    # [node] wall.position, sphere.position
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
    # [node] sphere.radius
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
    # [node] keyframes.interpolation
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

    # [node] wall, sphere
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
    # [node] sphere.name, wall.name
    # [feature] prop:InvisibleColliderItem.name
    name: display_name_property(
        "The collider name", allow_empty=False,
        name="Name",
        description="Display name for this collider",
    )  # pyright: ignore
    # [node] sphere.position, wall.position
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
    # [node] wall.normal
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
    # [node] sphere.radius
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
    # [node] sphere.hemisphere
    # [feature] prop:InvisibleColliderItem.hemisphere
    hemisphere: BoolProperty(
        name="Hemisphere",
        default=False,
        description="Bowl shape (top half open)",
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] sphere.invert
    # [feature] prop:InvisibleColliderItem.invert
    invert: BoolProperty(
        name="Invert",
        default=False,
        description="Collision on inside of sphere",
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] sphere.contact_gap, wall.contact_gap
    # [feature] prop:InvisibleColliderItem.contact_gap
    contact_gap: FloatProperty(
        name="Contact Gap",
        default=0.001,
        min=0.0,
        precision=4,
        description="Contact gap tolerance (scaled by World Scaling before use)",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] sphere.friction, wall.friction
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
    # [node] sphere.thickness, wall.thickness
    # [feature] prop:InvisibleColliderItem.thickness
    thickness: FloatProperty(
        name="Max Penetration Depth",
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
    # [node] sphere.enable_active_duration, wall.enable_active_duration
    # [feature] prop:InvisibleColliderItem.enable_active_duration
    enable_active_duration: BoolProperty(
        name="Active Duration",
        default=False,
        description="If set, collider stops acting at the specified Blender frame",
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] sphere.active_duration, wall.active_duration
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
    # [node] action.set_viewport_preview
    # [feature] prop:InvisibleColliderItem.show_preview
    show_preview: BoolProperty(
        name="Preview",
        default=False,
        description="Show collider preview in viewport",
        update=lambda self, ctx: _invalidate_collider_overlay(),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] keyframes
    # [feature] prop:InvisibleColliderItem.keyframes
    keyframes: CollectionProperty(type=InvisibleColliderKeyframe)  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:InvisibleColliderItem.keyframes_index
    keyframes_index: IntProperty(
        name="Selected Keyframe",
        description="The row picked in the list. Click a row to pick it",
        default=0, options=NOT_ANIMATABLE,
    )  # pyright: ignore


class VelocityKeyframe(PropertyGroup):
    # [node] none: Apply's own mark on what it wrote, not a setting
    # [feature] prop:VelocityKeyframe.from_graph
    from_graph: BoolProperty(options={"HIDDEN"})  # pyright: ignore
    # [node] velocity.frame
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
    # [node] velocity.enable_translational
    # [feature] prop:VelocityKeyframe.enable_translational
    enable_translational: BoolProperty(
        name="Enable Translational Velocity Overwrite",
        default=True,
        description="Overwrite the object's translational velocity at this frame",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] velocity.direction
    # [feature] prop:VelocityKeyframe.direction
    direction: FloatVectorProperty(
        name="Direction", subtype="XYZ", size=3,
        default=(0.0, 0.0, 0.0),
        description="Velocity direction (normalized before use)",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] velocity.speed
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
    # [node] velocity.enable_angular
    # [feature] prop:VelocityKeyframe.enable_angular
    enable_angular: BoolProperty(
        name="Enable Angular Velocity Overwrite",
        default=False,
        description="Overwrite the object's angular (spin) velocity at this frame",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] velocity.angular_axis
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
    # [node] velocity.angular_axis_custom
    # [feature] prop:VelocityKeyframe.angular_axis_custom
    angular_axis_custom: FloatVectorProperty(
        name="Custom Axis", subtype="XYZ", size=3,
        default=(0.0, 0.0, 1.0),
        description="Custom world-space spin axis (normalized before use); used when Spin Axis is Custom",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] velocity.angular_speed
    # [feature] prop:VelocityKeyframe.angular_speed
    angular_speed: FloatProperty(
        name="Angular Speed (°/s)", default=0.0, precision=2,
        description="Signed spin speed in degrees per second about the chosen axis (0 = no spin)",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] none: no panel draws it
    # [feature] prop:VelocityKeyframe.preview
    preview: BoolProperty(
        name="Preview Direction",
        default=False,
        description="Show velocity direction in viewport",
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore


class CollisionWindowEntry(PropertyGroup):
    # [node] none: Apply's own mark on what it wrote, not a setting
    # [feature] prop:CollisionWindowEntry.from_graph
    from_graph: BoolProperty(options={"HIDDEN"})  # pyright: ignore
    # [node] collision_window.frame_start
    # [feature] prop:CollisionWindowEntry.frame_start
    frame_start: IntProperty(
        name="Start Frame", default=1, min=1, max=MAX_TIMELINE_FRAME,
        description="Frame when collision becomes active",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] collision_window.frame_end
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

    # [node] none: Apply's own mark on what it wrote, not a setting
    # [feature] prop:StaticOpItem.from_graph
    from_graph: BoolProperty(options={"HIDDEN"})  # pyright: ignore
    # [node] action.set_viewport_preview
    # [feature] prop:StaticOpItem.show_overlay
    show_overlay: BoolProperty(
        name="Show Overlay",
        default=False,
        description="Show this op's preview in the 3D viewport",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] static_operation.op_type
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
    # [node] static_operation.delta
    # [feature] prop:StaticOpItem.delta
    delta: FloatVectorProperty(
        name="Delta (m)", subtype="XYZ", default=(0.0, 0.0, 0.0),
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Spin, always around the object origin
    # [node] static_operation.spin_axis
    # [feature] prop:StaticOpItem.spin_axis
    spin_axis: FloatVectorProperty(
        name="Axis", subtype="XYZ", default=(0.0, 0.0, 1.0),
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] static_operation.spin_angular_velocity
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
    # [node] static_operation.scale_factor
    # [feature] prop:StaticOpItem.scale_factor
    scale_factor: FloatProperty(name="Factor", default=1.0, min=0.01, update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # Common time range (in frames; converted to seconds at encode time)
    # [node] static_operation.frame_start
    # [feature] prop:StaticOpItem.frame_start
    frame_start: IntProperty(name="Start", default=1, min=1, max=MAX_TIMELINE_FRAME, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] static_operation.frame_end
    # [feature] prop:StaticOpItem.frame_end
    frame_end: IntProperty(name="End", default=60, min=1, max=MAX_TIMELINE_FRAME, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] static_operation.transition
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

    # [node] allow_intersection.where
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

    # [node] force_field_target.groups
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
    # [node] force_field_target.source
    # [feature] prop:ForceFieldTarget.source_name
    source_name: StringProperty()  # pyright: ignore
    # [node] force_field_target.groups
    # [feature] prop:ForceFieldTarget.apply_all
    apply_all: BoolProperty(
        name="Apply to All Groups",
        default=True,
        description="Push every simulated group; turn off to choose the groups",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] force_field_target.groups
    # [feature] prop:ForceFieldTarget.groups
    groups: CollectionProperty(type=ForceFieldGroupRef, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:ForceFieldTarget.groups_index
    groups_index: IntProperty(
        name="Selected Group",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore


def _sim_name(self):
    return self.get("name", "")


def _set_sim_name(self, value):
    from ..core.display_names import name_text_refusal
    from ..models.fluid_sims import claim_name, unique_name
    from ..models.groups import get_addon_data

    refusal = name_text_refusal(iface_("The simulator name"), value)
    if refusal:
        raise ValueError(refusal)
    state = get_addon_data(self.id_data).state
    self["name"] = unique_name(value, {s.name for s in state.fluid_sims if s.as_pointer() != self.as_pointer()})
    claim_name(state, self)


class FluidEmitterItem(PropertyGroup):
    """One object that blows air into a fluid simulator, held by its uuid."""

    # [feature] prop:FluidEmitterItem.name
    name: StringProperty()  # pyright: ignore
    # [feature] prop:FluidEmitterItem.uuid
    uuid: StringProperty()  # pyright: ignore
    # [node] fluid_emitter.aim
    # [feature] prop:FluidEmitterItem.aim
    aim: EnumProperty(
        name="Blow Along",
        items=[
            ("WORLD", "World Velocity", "A velocity along the world axes", "NONE", 0),
            ("OBJECT", "Object Axis",
             "A speed along the object's own Z axis, so that turning the object aims the air",
             "NONE", 1),
        ],
        default="WORLD",
        description="What sets the direction in which the air is blown",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_emitter.speed
    # [feature] prop:FluidEmitterItem.speed
    speed: FloatProperty(
        name="Speed (m/s)",
        default=5.0,
        min=0.0,
        soft_max=30.0,
        precision=2,
        description=(
            "Speed at which the object blows the air out, along its own Z axis. "
            "The object's own motion is added to it"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_emitter.velocity
    # [feature] prop:FluidEmitterItem.velocity
    velocity: FloatVectorProperty(
        name="Velocity (m/s)",
        size=3,
        default=(0.0, 0.0, 0.0),
        precision=2,
        subtype="XYZ",
        description=(
            "Speed at which the object blows the air out, along the world axes. "
            "The object's own motion is added to it"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_emitter.use_frame_range
    # [feature] prop:FluidEmitterItem.use_frame_range
    use_frame_range: BoolProperty(
        name="Limit to Frames",
        default=False,
        description="Blow only between two frames. Off blows during the whole simulation",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_emitter.frame_start
    # [feature] prop:FluidEmitterItem.frame_start
    frame_start: IntProperty(
        name="Start Frame",
        default=1,
        min=0,
        max=MAX_TIMELINE_FRAME,
        description="Frame at which it starts to blow",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_emitter.frame_end
    # [feature] prop:FluidEmitterItem.frame_end
    frame_end: IntProperty(
        name="End Frame",
        default=60,
        min=0,
        max=MAX_TIMELINE_FRAME,
        description="Frame at which it stops",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore


class FluidSimItem(PropertyGroup):
    """One fluid simulator: air that pushes the groups that pick it and is
    pushed by them. The groups name it by ``uuid``."""

    # [feature] prop:FluidSimItem.uuid
    uuid: StringProperty(options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] fluid_sim.name
    # [feature] prop:FluidSimItem.name
    name: StringProperty(
        name="Name", description="Name of the simulator. The groups pick it by this name",
        get=_sim_name, set=_set_sim_name, options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.cell_from
    # [feature] prop:FluidSimItem.cell_from
    cell_from: EnumProperty(
        name="Cell Size From",
        items=[
            ("VALUE", "Value", "Cells of the size you set", "NONE", 0),
            ("TRIANGLE", "Smallest Triangle",
             "Cells as small as the smallest triangles of the objects, within the two limits below",
             "NONE", 1),
        ],
        default="VALUE",
        description="What sets the size of the smallest cells of air",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.cells_per_edge
    # [feature] prop:FluidSimItem.cells_per_edge
    cells_per_edge: FloatProperty(
        name="Cells per Edge",
        default=1.0,
        min=0.1,
        soft_max=4.0,
        max=16.0,
        precision=2,
        description=(
            "Cells along the edge of the objects' smallest triangles. Slivers that hold less than "
            "a hundredth of the surface are left out"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.smallest_cell
    # [feature] prop:FluidSimItem.smallest_cell
    smallest_cell: FloatProperty(
        name="Smallest Cell",
        default=0.005,
        min=0.0001,
        soft_max=0.1,
        max=1000.0,
        precision=4,
        step=0.1,
        subtype="DISTANCE",
        description="The cells never get smaller than this, however small the triangles are",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.object_share
    # [feature] prop:FluidSimItem.object_share
    object_share: FloatProperty(
        name="Share for Objects",
        default=0.33,
        min=0.05,
        max=0.9,
        precision=2,
        subtype="FACTOR",
        description=(
            "Most of Max Cells that the grid around the objects may take at the start. The cells "
            "are made larger until it holds. The rest is for the moving air"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.cell_size
    # [feature] prop:FluidSimItem.cell_size
    cell_size: FloatProperty(
        name="Cell Size",
        default=0.02,
        min=0.0001,
        soft_min=0.001,
        soft_max=1.0,
        max=1000.0,
        precision=4,
        step=0.1,
        subtype="DISTANCE",
        description=(
            "Size of the smallest cells of air. They follow the objects and the moving air, "
            "and quiet air takes larger ones. Smaller shows finer swirls and takes longer"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.max_cells
    # [feature] prop:FluidSimItem.max_cells
    max_cells: IntProperty(
        name="Max Cells",
        default=4000000,
        min=4096,
        soft_min=100000,
        soft_max=64000000,
        max=1000000000,
        description=(
            "Most cells the simulator may use. Past it, quiet regions take larger cells. "
            "More cells need more GPU memory"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.air_density
    # [feature] prop:FluidSimItem.air_density
    air_density: FloatProperty(
        name="Air Density (kg/m\u00b3)",
        default=1.2,
        min=0.0001,
        soft_max=10.0,
        max=100000.0,
        precision=3,
        description="Weight of the air. Heavier air pushes the objects harder",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.wind
    # [feature] prop:FluidSimItem.wind
    wind: FloatVectorProperty(
        name="Wind (m/s)",
        size=3,
        default=(0.0, 0.0, 0.0),
        precision=2,
        subtype="XYZ",
        description="Velocity of the air at the start and far away from the objects, along the world axes",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.vorticity
    # [feature] prop:FluidSimItem.vorticity
    vorticity: FloatProperty(
        name="Vorticity",
        default=0.0,
        min=0.0,
        max=1.0,
        precision=3,
        subtype="FACTOR",
        description="Strengthens small swirls that the cells are too coarse to keep",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.detail
    # [feature] prop:FluidSimItem.detail
    detail: FloatProperty(
        name="Detail",
        default=1.0,
        min=0.1,
        max=10.0,
        precision=2,
        description=(
            "How readily the moving air gets smaller cells. 4 gives about one size smaller. "
            "More shows finer swirls and needs more cells"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.surface_cells
    # [feature] prop:FluidSimItem.surface_cells
    surface_cells: IntProperty(
        name="Fine Cells around Objects",
        default=4,
        min=3,
        soft_max=16,
        max=64,
        description=(
            "Cells of the smallest size kept on each side of an object's surface. More resolves the "
            "air near objects better and needs more cells"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.levels
    # [feature] prop:FluidSimItem.levels
    levels: IntProperty(
        name="Cell Sizes",
        default=11,
        min=1,
        max=11,
        description=(
            "Most cell sizes the grid may use, each twice the one before. Fewer keeps the far air "
            "finer and needs more cells"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.rebuild_every
    # [feature] prop:FluidSimItem.rebuild_every
    rebuild_every: IntProperty(
        name="Rebuild Every (steps)",
        default=4,
        min=1,
        soft_max=16,
        max=100,
        description=(
            "Steps between two rebuilds of the grid. Fewer follows the flow closer and takes longer. "
            "An object that nears the edge of its small cells has the grid rebuilt earlier"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.max_iterations
    # [feature] prop:FluidSimItem.max_iterations
    max_iterations: IntProperty(
        name="Max Iterations",
        default=200,
        min=1,
        soft_max=1000,
        max=10000,
        description=(
            "Most iterations of each step's pressure solve. The solve usually ends sooner, at its "
            "residual. Fewer bounds the time of a step and can leave the air leaking through the "
            "objects"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.residual
    # [feature] prop:FluidSimItem.residual
    residual: FloatProperty(
        name="Relative Residual",
        default=1e-4,
        min=1e-6,
        max=0.1,
        precision=6,
        step=0.001,
        description=(
            "The pressure solve ends when its error is this part of what it started from. Smaller "
            "keeps the air tighter around the objects and takes longer. Type 1e-5 for 0.00001"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.residual_speed
    # [feature] prop:FluidSimItem.residual_speed
    residual_speed: FloatProperty(
        name="Absolute Residual (m/s)",
        default=0.0,
        min=0.0,
        soft_max=0.1,
        max=1000.0,
        precision=6,
        step=0.01,
        description=(
            "The pressure solve also ends when the flow still left into a cell is below this in the "
            "mean. Saves time in calm air. 0 turns it off"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.sweeps
    # [feature] prop:FluidSimItem.sweeps
    sweeps: IntProperty(
        name="Smoothing Sweeps",
        default=2,
        min=1,
        soft_max=8,
        max=16,
        description=(
            "Smoothing sweeps on each level of the solver's cycle. More takes fewer iterations, each "
            "of them longer"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.stop_unsolved
    # [feature] prop:FluidSimItem.stop_unsolved
    stop_unsolved: BoolProperty(
        name="Stop at the Limit",
        default=False,
        description=(
            "End the simulation when a pressure solve reaches Max Iterations before its residual. Off "
            "goes on with what it has, and the panel says so"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] fluid_sim.two_way
    # [feature] prop:FluidSimItem.two_way
    two_way: BoolProperty(
        name="Air Pushes Objects",
        default=True,
        description=(
            "Off lets the objects move the air without feeling it"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [feature] prop:FluidSimItem.emitters
    emitters: CollectionProperty(type=FluidEmitterItem, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:FluidSimItem.emitters_index
    emitters_index: IntProperty(
        name="Selected Emitter",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore


class AssignedObject(PropertyGroup):
    # [node] group.objects
    # [feature] prop:AssignedObject.name
    name: StringProperty()  # pyright: ignore
    # [feature] prop:AssignedObject.uuid
    uuid: StringProperty()  # pyright: ignore

    def update_included(self, context):
        """Update overlays when included state changes"""
        from ..ui.dynamics.overlay import apply_object_overlays

        apply_object_overlays()

    # [node] include.included
    # [feature] prop:AssignedObject.included
    included: BoolProperty(
        name="Include",
        default=True,
        description="Include this object in the simulation",
        update=update_included,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] refine_in_passes.refine_in_passes
    # [feature] prop:AssignedObject.refine_in_passes
    refine_in_passes: BoolProperty(
        name="Refine in Passes",
        default=True,
        description="Give this cloth more triangles between the passes of a run. "
        "Off, it keeps its own mesh in every pass",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] velocity
    # [feature] prop:AssignedObject.velocity_keyframes
    velocity_keyframes: CollectionProperty(type=VelocityKeyframe)  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:AssignedObject.velocity_keyframes_index
    velocity_keyframes_index: IntProperty(
        name="Selected Velocity Keyframe",
        description="The row picked in the list. Click a row to pick it",
        default=0, options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] collision_window
    # [feature] prop:AssignedObject.collision_windows
    collision_windows: CollectionProperty(type=CollisionWindowEntry)  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:AssignedObject.collision_windows_index
    collision_windows_index: IntProperty(
        name="Selected Collision Window",
        description="The row picked in the list. Click a row to pick it",
        default=0, options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # PDRD hinge joint (per object): pin the body and lock its rotation to a
    # single principal (PCA) axis. Per-object because one PDRD group can hold
    # several bodies (e.g. a gear train), each on its own axle.
    # [node] hinge.enable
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
    # [node] hinge.pca_axis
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
    # [node] object_locks.lock_translation_enable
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
    # [node] object_locks.lock_translation_all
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
    # [node] object_locks.lock_translation_axis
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
    # [node] object_locks.lock_rotation_enable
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
    # [node] object_locks.lock_rotation_all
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
    # [node] object_locks.lock_rotation_axis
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
    # [node] object_locks.lock_rotation_prohibit_axis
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
    # [node] bend_reference.source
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
    # [node] bend_reference.name
    # [feature] prop:AssignedObject.bend_ref_name
    bend_ref_name: StringProperty(default="")  # pyright: ignore
    # [node] bend_reference.name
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
    # (``bend_ref_source``). ``UV_PATTERN`` cuts the object flat from a UV map
    # (``core/pattern.py``). Numeric IDs are explicit so a later item cannot
    # remap a saved file.
    # [node] rest_shape.source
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
            (
                "UV_PATTERN", "Flat Pattern (UV Map)",
                "The object is cut flat, as a tailor cuts cloth: its UV map "
                "times the Pattern Scale is the piece on the table, every edge "
                "pulls toward its length there, and the pose at the start is "
                "only where the piece begins",
                "GROUP_UVS", 2,
            ),
        ],
        default="INITIAL",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] rest_shape.pattern_uv_map
    # [feature] prop:AssignedObject.pattern_uv_map
    pattern_uv_map: StringProperty(
        name="UV Map",
        default="",
        description=(
            "UV map holding the flat pattern of this object. Empty uses the "
            "active UV map"
        ),
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] rest_shape.pattern_scale
    # [feature] prop:AssignedObject.pattern_scale
    pattern_scale: FloatProperty(
        name="Pattern Scale",
        default=1.0,
        min=1e-4,
        max=1e4,
        soft_min=0.01,
        soft_max=10.0,
        precision=4,
        description=(
            "Meters per UV unit: how large the UV square is on the table. The "
            "cut size of the object is its UV map times this"
        ),
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # The grainline of a SHELL piece (``core/grain.py``): the direction of its
    # warp threads on its UV map, which directional bending, shrink and the
    # membrane are read along.
    # [node] grainline.angle
    # [feature] prop:AssignedObject.grain_angle
    grain_angle: FloatProperty(
        name="Grain",
        subtype="ANGLE",
        default=0.0,
        min=-math.pi,
        max=math.pi,
        step=1500,
        precision=1,
        description=(
            "Direction of the warp threads on the UV map, counterclockwise "
            "from U. 0 is along U, 90 along V, 45 a piece cut on the bias. The "
            "arrow on the piece shows it"
        ),
        update=_invalidate_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] static_operation
    # [feature] prop:AssignedObject.static_ops
    static_ops: CollectionProperty(type=StaticOpItem)  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:AssignedObject.static_ops_index
    static_ops_index: IntProperty(
        name="Selected Move",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options={"HIDDEN"},
    )  # pyright: ignore

    # Per-object tetrahedralizer config (SOLID only; ignored otherwise).
    # The backend picker and its knobs live on the object, not the group,
    # so each SOLID mesh in a group can choose fTetWild or TetGen and its
    # own overrides (mirrors the per-object Velocity Overwrite surface).
    #
    # Numeric IDs are explicit: Blender stores EnumProperty values as the
    # item's integer when none is given, so renaming/reordering items
    # would silently remap the backend on existing .blend files.
    # [node] tetrahedralizer.tet_backend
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
    # [node] tetrahedralizer.ftetwild_edge_length_fac
    # [feature] prop:AssignedObject.ftetwild_override_edge_length_fac
    ftetwild_override_edge_length_fac: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] tetrahedralizer.ftetwild_edge_length_fac
    # [feature] prop:AssignedObject.ftetwild_edge_length_fac
    ftetwild_edge_length_fac: FloatProperty(
        name="Edge Length Factor",
        default=0.05, min=1e-4, max=1.0, precision=4,
        description="Ideal tet edge length as fraction of bbox diagonal (fTetWild -l)",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] tetrahedralizer.ftetwild_epsilon
    # [feature] prop:AssignedObject.ftetwild_override_epsilon
    ftetwild_override_epsilon: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] tetrahedralizer.ftetwild_epsilon
    # [feature] prop:AssignedObject.ftetwild_epsilon
    ftetwild_epsilon: FloatProperty(
        name="Epsilon",
        default=1e-3, min=1e-6, max=1.0, precision=6,
        description="Envelope size as fraction of bbox diagonal (fTetWild -e)",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] tetrahedralizer.ftetwild_stop_energy
    # [feature] prop:AssignedObject.ftetwild_override_stop_energy
    ftetwild_override_stop_energy: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] tetrahedralizer.ftetwild_stop_energy
    # [feature] prop:AssignedObject.ftetwild_stop_energy
    ftetwild_stop_energy: FloatProperty(
        name="Stop Energy",
        default=10.0, min=3.0, max=1000.0,
        description="AMIPS energy threshold; larger = faster, lower quality",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] tetrahedralizer.ftetwild_num_opt_iter
    # [feature] prop:AssignedObject.ftetwild_override_num_opt_iter
    ftetwild_override_num_opt_iter: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] tetrahedralizer.ftetwild_num_opt_iter
    # [feature] prop:AssignedObject.ftetwild_num_opt_iter
    ftetwild_num_opt_iter: IntProperty(
        name="Max Opt Iterations",
        default=80, min=1, max=1000,
        description="Maximum fTetWild optimization passes",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] tetrahedralizer.ftetwild_optimize
    # [feature] prop:AssignedObject.ftetwild_override_optimize
    ftetwild_override_optimize: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] tetrahedralizer.ftetwild_optimize
    # [feature] prop:AssignedObject.ftetwild_optimize
    ftetwild_optimize: BoolProperty(
        name="Optimize", default=True,
        description="Improve cell quality (slower)",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] tetrahedralizer.ftetwild_simplify
    # [feature] prop:AssignedObject.ftetwild_override_simplify
    ftetwild_override_simplify: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] tetrahedralizer.ftetwild_simplify
    # [feature] prop:AssignedObject.ftetwild_simplify
    ftetwild_simplify: BoolProperty(
        name="Simplify Input", default=True,
        description="Simplify the input surface before tetrahedralization",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] tetrahedralizer.ftetwild_coarsen
    # [feature] prop:AssignedObject.ftetwild_override_coarsen
    ftetwild_override_coarsen: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] tetrahedralizer.ftetwild_coarsen
    # [feature] prop:AssignedObject.ftetwild_coarsen
    ftetwild_coarsen: BoolProperty(
        name="Coarsen Output", default=False,
        description="Coarsen output while preserving quality",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # TetGen per-field overrides. The surface is always preserved (nobisect
    # / -Y); these only tune the interior refinement.
    # [node] tetrahedralizer.tetgen_min_ratio
    # [feature] prop:AssignedObject.tetgen_override_min_ratio
    tetgen_override_min_ratio: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] tetrahedralizer.tetgen_min_ratio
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
    # [node] tetrahedralizer.tetgen_max_volume
    # [feature] prop:AssignedObject.tetgen_override_max_volume
    tetgen_override_max_volume: BoolProperty(name="Override", default=False, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] tetrahedralizer.tetgen_max_volume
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
        # One on the clipboard is drawn nowhere.
        if isinstance(self.id_data, WindowManager):
            return
        from ..models.groups import invalidate_overlays
        invalidate_overlays()

    # [node] none: Apply's own mark on what it wrote, not a setting
    # [feature] prop:PinOperation.from_graph
    from_graph: BoolProperty(options={"HIDDEN"})  # pyright: ignore
    # [node] action.set_viewport_preview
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
    # [node] pin_operation.op_type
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
    # [node] pin_operation.delta
    # [feature] prop:PinOperation.delta
    delta: FloatVectorProperty(name="Delta (m)", subtype="XYZ", default=(0, 0, 0), update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # Spin params
    # [node] pin_operation.spin_axis
    # [feature] prop:PinOperation.spin_axis
    spin_axis: FloatVectorProperty(name="Axis", subtype="XYZ", default=(1, 0, 0), update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] pin_operation.spin_angular_velocity
    # [feature] prop:PinOperation.spin_angular_velocity
    spin_angular_velocity: FloatProperty(name="Angular Velocity (\u00b0/s)", default=360.0, description="Degrees per second", update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] pin_operation.spin_flip
    # [feature] prop:PinOperation.spin_flip
    spin_flip: BoolProperty(name="Flip Direction", default=False, description="Reverse the spin rotation direction", update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] pin_operation.spin_center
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
    # [node] pin_operation.spin_center_mode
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
    # [node] pin_operation.spin_center_vertex
    # [feature] prop:PinOperation.spin_center_vertex
    spin_center_vertex: IntProperty(name="Vertex Index", default=-1, description="Vertex index for center", update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] action.set_viewport_preview
    # [feature] prop:PinOperation.show_vertex_spin
    show_vertex_spin: BoolProperty(
        name="Show Vertex",
        default=False,
        description="Highlight the center vertex in the viewport",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] pin_operation.spin_center_direction
    # [feature] prop:PinOperation.spin_center_direction
    spin_center_direction: FloatVectorProperty(
        name="Direction", subtype="XYZ", default=(0, 0, -1),
        description="Direction to select vertices furthest towards",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] action.set_viewport_preview
    # [feature] prop:PinOperation.show_max_towards_spin
    show_max_towards_spin: BoolProperty(
        name="Show Max Towards",
        default=False,
        description="Visualize selected vertices and direction",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Scale params
    # [node] pin_operation.scale_factor
    # [feature] prop:PinOperation.scale_factor
    scale_factor: FloatProperty(name="Factor", default=1.0, min=0.01, update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] pin_operation.scale_center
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
    # [node] pin_operation.scale_center_mode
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
    # [node] pin_operation.scale_center_vertex
    # [feature] prop:PinOperation.scale_center_vertex
    scale_center_vertex: IntProperty(name="Vertex Index", default=-1, description="Vertex index for center", update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] action.set_viewport_preview
    # [feature] prop:PinOperation.show_vertex_scale
    show_vertex_scale: BoolProperty(
        name="Show Vertex",
        default=False,
        description="Highlight the center vertex in the viewport",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] pin_operation.scale_center_direction
    # [feature] prop:PinOperation.scale_center_direction
    scale_center_direction: FloatVectorProperty(
        name="Direction", subtype="XYZ", default=(0, 0, -1),
        description="Direction to select vertices furthest towards",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] action.set_viewport_preview
    # [feature] prop:PinOperation.show_max_towards_scale
    show_max_towards_scale: BoolProperty(
        name="Show Max Towards",
        default=False,
        description="Visualize selected vertices and direction",
        update=_on_overlay_changed,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Torque params
    # [node] pin_operation.torque_axis_component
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
    # [node] pin_operation.torque_magnitude
    # [feature] prop:PinOperation.torque_magnitude
    torque_magnitude: FloatProperty(name="Magnitude (N\u00b7m)", default=1.0, description="Torque in Newton-metres", update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] pin_operation.torque_flip
    # [feature] prop:PinOperation.torque_flip
    torque_flip: BoolProperty(name="Flip Direction", default=False, description="Reverse the torque rotation direction", update=_on_overlay_changed, options=NOT_ANIMATABLE)  # pyright: ignore
    # Common time range (in frames)
    # [node] pin_operation.frame_start
    # [feature] prop:PinOperation.frame_start
    frame_start: IntProperty(name="Start", default=1, min=1, max=MAX_TIMELINE_FRAME, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] pin_operation.frame_end
    # [feature] prop:PinOperation.frame_end
    frame_end: IntProperty(name="End", default=60, min=1, max=MAX_TIMELINE_FRAME, options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] pin_operation.transition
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

    # [node] material.map_samples, weight_map.samples
    # [feature] prop:MaterialMapSample.frame
    frame: IntProperty(
        name="Frame",
        default=1,
        min=1,
        max=MAX_TIMELINE_FRAME,
        description="Frame at which the weights are exactly this source",
        options=set(),
    )  # pyright: ignore
    # [node] vertex_attribute, weight_map.samples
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
    # [node] vertex_attribute.name, weight_map.samples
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
    # [node] material, weight_map.parameter
    # [feature] prop:MaterialMapItem.parameter
    parameter: EnumProperty(
        name="Parameter",
        items=_material_map_items(),
        description="Material parameter this map varies across the surface",
        options=set(),
    )  # pyright: ignore
    # [node] vertex_attribute, weight_map.source_type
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
    # [node] vertex_attribute.name, weight_map.source_name
    # [feature] prop:MaterialMapItem.source_name
    source_name: display_name_property(  # pyright: ignore
        "The source name", allow_empty=True, key="source_name",
        name="Name",
        description="Vertex group or attribute holding the weights",
        options=set(),
    )
    # [node] map_range.to_max, weight_map.target_value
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
    # [node] material
    # [feature] prop:MaterialMapItem.enabled
    enabled: BoolProperty(
        name="Enable",
        default=True,
        description="Include this map in the simulation",
        options=set(),
    )  # pyright: ignore
    # [node] material.map_samples, weight_map.samples
    # [feature] prop:MaterialMapItem.samples
    samples: CollectionProperty(
        type=MaterialMapSample,
        options=set(),
    )  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:MaterialMapItem.samples_index
    samples_index: IntProperty(
        name="Selected Sample",
        description="The row picked in the list. Click a row to pick it",
        default=0, options={"HIDDEN"},
    )  # pyright: ignore


def _followed_surface(self):
    from ..core.pin_follow import followed_name
    return followed_name(self)


def _follow_surface(self, value):
    from ..core.pin_follow import set_followed
    from ..models.groups import invalidate_overlays
    set_followed(self, value)
    invalidate_overlays()


def _offered_surfaces(self, _context, _text):
    from ..core.pin_follow import collider_names
    return collider_names(self.id_data)


class PinVertexGroupItem(PropertyGroup):

    def _invalidate_pin_overlay(self, context):
        from ..models.groups import invalidate_overlays
        invalidate_overlays()

    # [node] pin.vertex_group
    # [feature] prop:PinVertexGroupItem.name
    name: StringProperty()  # pyright: ignore  # [ObjectName][VertexGroupName]
    # [feature] prop:PinVertexGroupItem.object_uuid
    object_uuid: StringProperty()  # pyright: ignore
    # [feature] prop:PinVertexGroupItem.vg_hash
    vg_hash: StringProperty()  # pyright: ignore  # 64-bit content hash of VG vertex indices
    # [node] action.set_viewport_preview
    # [feature] prop:PinVertexGroupItem.show_overlay
    show_overlay: BoolProperty(
        name="Show",
        default=True,
        description="Show this pin's vertices as overlay circles in the viewport",
        update=_invalidate_pin_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] pin.use_pin_duration
    # [feature] prop:PinVertexGroupItem.use_pin_duration
    use_pin_duration: BoolProperty(
        name="Duration",
        default=False,
        description="Limit how long this pin is active",
        update=_invalidate_pin_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] pin.pin_duration
    # [feature] prop:PinVertexGroupItem.pin_duration
    pin_duration: IntProperty(
        name="Active For",
        default=60,
        min=1,
        description="Number of frames this pin is active for",
        update=_invalidate_pin_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] pin.use_pull
    # [feature] prop:PinVertexGroupItem.use_pull
    use_pull: BoolProperty(
        name="Pull",
        default=False,
        description="Use pull force instead of hard constraint",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Credit: Armature-driven soft bodies that stay soft were requested by
    # ilisho (GitHub issue #55).
    # [node] pin.pull_strength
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
    # [node] pin.fix_weight_threshold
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
    # The collider this pin follows (core/pin_follow.py): its UUID, and its
    # name for the day it is gone. ``follow_surface`` reads and writes both.
    # [node] pin.follow_surface
    # [feature] prop:PinVertexGroupItem.follow_uuid
    follow_uuid: StringProperty(options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] pin.follow_surface
    # [feature] prop:PinVertexGroupItem.follow_name
    follow_name: StringProperty(options=NOT_ANIMATABLE)  # pyright: ignore
    # [node] pin.follow_surface
    # [feature] prop:PinVertexGroupItem.follow_surface
    follow_surface: StringProperty(
        name="Follow Surface",
        description=(
            "A Static collider this pin moves and turns with. Each pinned "
            "vertex keeps its place on the nearest skin of the collider at the "
            "starting frame. Empty: the pin does not follow"
        ),
        get=_followed_surface,
        set=_follow_surface,
        search=_offered_surfaces,
        search_options={"SORT"},
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # [node] pin.operations
    # [feature] prop:PinVertexGroupItem.operations
    operations: CollectionProperty(type=PinOperation)  # pyright: ignore
    # [node] none: which row of the list is picked
    # [feature] prop:PinVertexGroupItem.operations_index
    operations_index: IntProperty(
        name="Selected Operation",
        description="The row picked in the list. Click a row to pick it",
        default=-1, options=NOT_ANIMATABLE,
    )  # pyright: ignore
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
    # [node] pin.track_rest_pose_deformation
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
    # [node] pin.allow_intersection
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
