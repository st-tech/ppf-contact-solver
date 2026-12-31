# File: encoder/params.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import json

import numpy as np

from ...models.groups import (
    PRECOND_SOLVER_NAMES,
    contact_gap_limit_fraction,
    get_addon_data,
    iterate_object_groups,
    member_index,
    multigrid_refusal,
)
from ...models.intersection_allowances import (
    EXISTING_ALLOWANCE,
    INTER_GROUP_ALLOWANCE,
    INTER_OBJECT_ALLOWANCE,
    SELF_ALLOWANCE,
    allowance_applies_to_all,
    allowance_enabled,
    allowed_object_uuids,
)
from ...models.material_maps import (
    KEEP_FOLDS_RATE, ease_in_conflict, eases_in, gate_open, keeps_folds, rest_shape_plasticity_conflict,
    to_solver_value, woven_model_refusal,
)
from . import (
    _normalize_and_scale,
    _swap_axes,
    _to_solver,
    check_frame_window,
    frame_to_time,
    resolve_solver_fps,
    resolve_start_frame,
    resolve_time_scale,
    resolve_world_scaling,
    resolve_gravity_3d,
    solver_gravity,
    solver_wind,
)
from .curve_refusal import refuse_unsampled_curves
from .. import seam_fold, sew_first
from ..limits import frame_range_refusal, step_size_refusal
from ..utils import pin_group_reads_steps, vertex_group_reads
from .dyn import _encode_dyn_params, _encode_invisible_colliders
from .scene_anim import encode_scene_param_anim
from .param_anim import encode_param_anim
from .steps import drain
from .material_maps import encode_material_map_steps
from .seam_factors import encode_material_factor_steps
from .mesh import compute_object_bounding_box_diagonal, evaluate_at_start_frame
from .pin import _encode_pin_config_steps
from ..pin_follow import track_steps
from ...i18n.text import iface_
from ..fluid_sim import check_welds
from ..fluid_sim import encode_steps as fluid_sim_steps


_FTETWILD_FLOAT_FIELDS = ("edge_length_fac", "epsilon", "stop_energy")
_FTETWILD_INT_FIELDS = ("num_opt_iter",)
_FTETWILD_BOOL_FIELDS = ("optimize", "simplify", "coarsen")


def _solver_value_or_zero(group, key: str, ui_value) -> float:
    """`key` in solver units, or 0.0 when the group's feature toggle is off.

    Zero is what a closed gate means for a static parameter: the solver builds
    the group with the term switched off. A map target has no such reading, so
    `encode_material_map_steps` refuses one instead of substituting a value.
    """
    value = to_solver_value(group, key, ui_value)
    return 0.0 if value is None else value


def _encode_obj_tet_kwargs(assigned) -> dict:
    """Build the per-object ``tetrahedralize()`` kwargs dict.

    The backend picker and its overrides live on the AssignedObject, so
    each SOLID mesh chooses its own tetrahedralizer. Returns ``{}`` for a
    plain fTetWild object with no overrides (no ``backend`` key), so the
    decoder treats it as "use fTetWild defaults" and the param hash for
    untouched scenes is unchanged. TetGen objects always carry
    ``backend="tetgen"`` so the choice survives even with no overrides.
    """
    kwargs: dict = {}
    backend = getattr(assigned, "tet_backend", "FTETWILD")
    if backend == "TETGEN":
        kwargs["backend"] = "tetgen"
        if getattr(assigned, "tetgen_override_min_ratio", False):
            kwargs["min_ratio"] = float(assigned.tetgen_min_ratio)
        if getattr(assigned, "tetgen_override_max_volume", False):
            max_vol = float(assigned.tetgen_max_volume)
            # 0 means "uncapped"; never forward a zero max volume.
            if max_vol > 0.0:
                kwargs["max_volume"] = max_vol
        return kwargs
    for field in _FTETWILD_FLOAT_FIELDS:
        if getattr(assigned, f"ftetwild_override_{field}", False):
            kwargs[field] = float(getattr(assigned, f"ftetwild_{field}"))
    for field in _FTETWILD_INT_FIELDS:
        if getattr(assigned, f"ftetwild_override_{field}", False):
            kwargs[field] = int(getattr(assigned, f"ftetwild_{field}"))
    for field in _FTETWILD_BOOL_FIELDS:
        if getattr(assigned, f"ftetwild_override_{field}", False):
            kwargs[field] = bool(getattr(assigned, f"ftetwild_{field}"))
    return kwargs


def _encode_soft_constraint(group) -> dict:
    """Map each included object of a STATIC group to its pin spring stiffness.

    Empty when the group holds its collider exactly, which is the default and
    keeps the param hash of untouched scenes unchanged.
    """
    if not getattr(group, "enable_soft_constraint", False):
        return {}
    stiffness = float(group.soft_constraint_stiffness)
    if not stiffness > 0.0:
        # The solver reads a pull weight of zero as "this pin is a hard fix",
        # so forwarding it would hand back the exact constraint the group asked
        # to drop, with nothing in the UI or the log to say so. The UI minimum
        # does not cover the MCP or material-profile paths that also write it.
        raise ValueError(
            iface_(
                "STATIC group '{group}' has soft constraints enabled with "
                "stiffness {stiffness}, which must be strictly positive. Zero is "
                "how the solver spells an exact pin, so it would silently keep the "
                "collider rigid. Raise Stiffness, or uncheck Apply Soft "
                "Constraints."
            ).format(group=group.name, stiffness=stiffness)
        )
    return {
        assigned.uuid: stiffness
        for assigned in group.assigned_objects
        if assigned.included
    }


def _air(state) -> dict:
    """How the air drags. The solver takes the density in kg/m3 and the drag
    with the square of the speed once it has a coefficient; without one its
    density is the drag for each m/s."""
    if state.real_air:
        return {"air-density": np.float32(state.real_air_density),
                "air-drag-coefficient": np.float32(state.real_air_drag),
                "air-drag-low-speed": np.float32(state.real_air_low_speed),
                "air-friction": np.float32(state.real_air_friction)}
    return {"air-density": np.float32(state.air_density),
            "air-friction": np.float32(state.air_friction)}


def _encode_scene_params(context, state, fps):
    """Build the scene-level parameter dict."""
    scene = context.scene
    frame_count = int(state.frame_count)
    auto_save = int(state.auto_save_interval) if bool(state.auto_save) else 0
    # Checkpoint retention. 0 keeps all (the solver's remove_old_files
    # early-returns on keep_number <= 0), which is required so any listed
    # checkpoint stays resumable. The state property defaults to 0.
    keep_states = int(getattr(state, "keep_states", 0))
    # Explicit per-frame save checkpoints, comma-separated solver 0-based
    # frame indices. The solver's SimArgs.checkpoints parses this string
    # and writes a resumable state at each listed frame, independent of the
    # auto-save cadence. Empty string when the artist listed no frames.
    checkpoints = ",".join(
        str(f) for f in state.convert_save_checkpoint_frames_to_remote()
    )
    # The solver stops a multigrid run that holds a rigid body, and it does so
    # after the transfer and the build. The scene is refused here instead,
    # with the sentence the panel shows under the picker.
    refusal = multigrid_refusal(scene, state)
    if refusal is not None:
        raise ValueError(refusal)

    # constraint-ghat is a scene-unit length the solver reads raw, so World
    # Scaling is applied to it here; gravity and wind are physical constants
    # and are not scaled (see resolve_world_scaling).
    world_scaling = resolve_world_scaling(state)

    # THE STEP-SIZE LIMIT, refused here with the sentence the panel shows: the
    # field's maximum keeps a slider inside it, but not a value set by script
    # or carried in from elsewhere, and the solver would refuse it anyway.
    refusal = step_size_refusal(float(state.step_size))
    if refusal is not None:
        raise ValueError(refusal)
    refusal = frame_range_refusal(resolve_start_frame(state), frame_count)
    if refusal is not None:
        raise ValueError(refusal)

    scene_params = {
        "dt": np.float32(state.step_size),
        "min-newton-steps": int(state.min_newton_steps),
        **_air(state),
        "friction-mode": str(state.friction_mode).lower(),
        "precond": PRECOND_SOLVER_NAMES[str(state.precond)],
        "schwarz-levels": 1 if state.schwarz_levels == "LEVEL_1" else 2,
        "gravity": solver_gravity(resolve_gravity_3d(state)),
        "wind": solver_wind(
            state.wind_direction, state.wind_strength, iface_("Wind"),
        ),
        # A count, so the starting frame does not enter: the solve always
        # produces remote frames 0..N-1, which playback places on Blender
        # frames start..start+N-1.
        "frames": frame_count - 1,
        "fps": fps,
        "isotropic-air-friction": np.float32(state.vertex_air_damp),
        "fix-xz": np.float32(state.fix_xz),
        "world-scaling": np.float32(world_scaling),
        "auto-save": auto_save,
        "keep-states": keep_states,
        "checkpoints": checkpoints,
        "line-search-max-t": np.float32(state.line_search_max_t),
        "constraint-ghat": np.float32(state.constraint_ghat * world_scaling),
        "cg-max-iter": int(state.cg_max_iter),
        "cg-tol": np.float32(state.cg_tol),
        "include-face-mass": bool(state.include_face_mass),
        "repeatable": bool(state.repeatable),
        "disable-contact": bool(state.disable_contact),
        "save-state-on-finish": bool(state.save_state_on_finish),
    }

    scene_params.update(sew_first.solver_params(scene, fps))

    # Stitch stiffness is per object: each SOLID and SHELL group emits its own
    # "stitch-stiffness" in _encode_group_params (applied to that object's
    # loose-edge stitches), and each merge pair carries its own stiffness in
    # the cross_stitch payload. There is no scene-level stitch stiffness.

    return scene_params


_ANGULAR_PCA_INDEX = {"PC1": 0, "PC2": 1, "PC3": 2}
_ANGULAR_WORLD_VECTOR = {
    "X": (1.0, 0.0, 0.0),
    "Y": (0.0, 1.0, 0.0),
    "Z": (0.0, 0.0, 1.0),
}


def _angular_axis_blender_vector(kf):
    """Blender-space spin axis for a fixed-axis (World X/Y/Z or Custom)
    velocity keyframe. Principal-axis modes (PC1-3) are resolved by the
    solver instead and never reach here."""
    return _ANGULAR_WORLD_VECTOR.get(kf.angular_axis, tuple(kf.angular_axis_custom))


def _initial_translational_velocity(assigned, start_frame, time_scale):
    """The translational velocity an object enters the solve with.

    The LAST translational keyframe at or before the starting frame wins: that
    is the value in effect at simulated time zero. Keys strictly after it go to
    "velocity-schedule" instead. Matching on the starting frame exactly would
    drop every key authored during a lead-in the solve does not cover, leaving
    the object at rest with no warning while a spin key on the same row (which
    clamps to t=0) still applied. At the default starting frame of 1 this
    selects the frame-1 key, since ``VelocityKeyframe.frame`` has ``min=1``.

    The speed is authored per ANIMATION second like every later key, so it is
    multiplied by *time_scale* here exactly as the schedule's keys are (see
    ``resolve_time_scale``); nothing downstream applies Time Scale to it.

    Written to vel.bin, which the solver scales by world_scaling on ingest
    (like geometry), so it must NOT be scaled here too (that double-scales to
    ws^2). The schedule is a dyn_param the solver does not scale, so it IS
    scaled there.
    """
    chosen = None
    for kf in assigned.velocity_keyframes:
        if not kf.enable_translational or kf.frame > start_frame:
            continue
        if chosen is None or kf.frame >= chosen.frame:
            chosen = kf
    if chosen is None:
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)
    return _swap_axes(_normalize_and_scale(
        chosen.direction, chosen.speed * time_scale,
        iface_("The velocity keyframe at frame {frame} of '{object}'").format(frame=chosen.frame, object=assigned.name),
    ))


def _encode_collision_windows(group, assigned, fps, start_frame):
    """One object's collision windows as ``[(t_start, t_end), ...]`` seconds.

    Each window is checked by ``check_frame_window`` first: one that ends
    before it starts, or starts before the starting frame, is refused naming
    the object and both frames. Shipped as authored, a zero-length window
    never admits contact (the solver's interval is half-open), and one cut
    off at the starting frame would end contact earlier than the artist set
    it to.
    """
    windows = []
    for cw in assigned.collision_windows:
        check_frame_window(
            iface_(
                "Object '{object}' in group '{group}': its collision window"
            ).format(object=assigned.name, group=group.name),
            cw.frame_start, cw.frame_end, start_frame,
        )
        windows.append((
            frame_to_time(cw.frame_start, fps, start_frame),
            frame_to_time(cw.frame_end, fps, start_frame),
        ))
    return windows


def _encode_lock_translation_axis(assigned) -> list[float]:
    """Solver-space, unit-length Lock Translation axis for one object.

    A world-space direction only (no world scaling: a line direction has
    no length to scale). Validated finite and non-zero BEFORE the axis
    swap and normalize, so a degenerate axis fails loudly here rather
    than reaching the solver as NaN or a silently-disabled zero vector.
    Raises fail loud: an enabled Lock Translation with a zero or non-finite
    axis is a scene-authoring error, not a "just disable it" case, since the
    UI already warns and defaults to a non-zero axis.
    """
    axis = np.array(
        [float(assigned.lock_translation_axis[i]) for i in range(3)],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(axis)):
        raise ValueError(
            iface_(
                "Object '{object}': Lock Translation axis must be finite; got "
                "{axis}"
            ).format(
                object=assigned.name,
                axis=repr(tuple(assigned.lock_translation_axis)),
            )
        )
    norm = float(np.linalg.norm(axis))
    if norm <= 0.0:
        raise ValueError(
            iface_(
                "Object '{object}': Lock Translation is enabled with a zero-length "
                "axis. Set a non-zero direction or disable Lock Translation."
            ).format(object=assigned.name)
        )
    return _swap_axes((axis / norm).tolist())


def _encode_lock_rotation_axis(assigned) -> list[float]:
    """Solver-space, unit-length Lock Rotation axis for one object.

    A world-space direction only (no world scaling: a rotation axis has
    no length to scale). Validated finite and non-zero BEFORE the axis
    swap and normalize, so a degenerate axis fails loudly here rather
    than reaching the solver as NaN or a silently-disabled zero vector.
    Raises fail loud: an enabled Lock Rotation with a zero or non-finite
    axis is a scene-authoring error, not a "just disable it" case, since
    the UI already warns and defaults to a non-zero axis. Mirrors
    `_encode_lock_translation_axis` above; the two features are encoded
    independently of each other.
    """
    axis = np.array(
        [float(assigned.lock_rotation_axis[i]) for i in range(3)],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(axis)):
        raise ValueError(
            iface_(
                "Object '{object}': Lock Rotation axis must be finite; got {axis}"
            ).format(
                object=assigned.name,
                axis=repr(tuple(assigned.lock_rotation_axis)),
            )
        )
    norm = float(np.linalg.norm(axis))
    if norm <= 0.0:
        raise ValueError(
            iface_(
                "Object '{object}': Lock Rotation is enabled with a zero-length "
                "axis. Set a non-zero direction or disable Lock Rotation."
            ).format(object=assigned.name)
        )
    return _swap_axes((axis / norm).tolist())


def _encode_force_field(context, groups, state, start_frame, frame_count, fps):
    """The scene's force fields and exact script, or ``None`` for neither.

    Each field object travels as its settings and a track of per-frame
    samples (``core.force_field.encode``), which the solver evaluates exactly
    at every vertex.
    """
    from ..force_field import encode_steps

    position_by_uuid = {group.uuid: i for i, group in enumerate(groups)}
    return (yield from encode_steps(
        context, state, start_frame, frame_count, fps, position_by_uuid))


def _encode_intersection_allowance(group, spec, object_uuids):
    """One intersection allowance, as the decoder takes it.

    The allowance is per OBJECT in the solver: the frontend reads each
    object's own material and resolves one policy byte per vertex. So a
    narrowed allowance needs no new mechanism below this line, only a value
    the decoder can apply per object.

    Returns a plain float while the allowance reaches every object of the
    group, which keeps the payload of a scene that never narrows one exactly
    what it was before narrowing existed. Once narrowed it returns
    ``{uuid: 1.0 | 0.0}`` over every INCLUDED object, stating both answers
    rather than leaving the unnamed objects to a default, so the payload says
    what each object was given instead of what it was not.
    """
    if not allowance_enabled(group, spec):
        return np.float32(0.0)
    if allowance_applies_to_all(group, spec):
        return np.float32(1.0)
    allowed = allowed_object_uuids(group, spec)
    return {
        obj_uuid: np.float32(1.0 if obj_uuid in allowed else 0.0)
        for obj_uuid in object_uuids
    }


def contact_lengths_follow_object_size(group) -> bool:
    """Whether ``group`` sizes its contact gap and offset from each object.

    True for a group in relative mode, where both lengths are fractions of an
    object's own bounding-box diagonal and so differ from one object of the
    group to the next. False for a group that authors one absolute distance,
    and for SAND, whose offset is its grain radius whatever the switch says.

    The switch is ``use_group_bounding_box_diagonal``. The identifier is saved
    in every ``.blend`` and is a public MCP name, so it keeps its spelling; the
    box it selects is the object's.
    """
    return (group.object_type != "SAND"
            and bool(group.use_group_bounding_box_diagonal))


def shell_energy_values(group) -> tuple[float, float, float]:
    """``(young-mod, bend, density)`` of a SHELL group in solver units, which
    weigh stretching against bending."""
    return (
        _solver_value_or_zero(group, "young-mod", group.shell_young_modulus),
        float(group.bend),
        float(group.shell_density),
    )


def object_contact_lengths(group, assigned, scale: float = 1.0) -> tuple[float, float]:
    """``(contact gap, contact offset)`` of one object of ``group``, times ``scale``.

    The one resolver for these two lengths: the encoder asks with the world
    scaling (the solver shrinks the mesh by it on ingest, so every branch here
    is a world-space length scaled by the same factor), and the snap operator
    and the fetch-time stitch closure ask with 1.0, in Blender units. Nothing
    stores a copy, so no reader can see a value an earlier encode left behind.

    ``assigned`` is the group's ``AssignedObject`` entry. It decides the answer
    only in relative mode, where both lengths are fractions of THAT object's
    bounding-box diagonal (``compute_object_bounding_box_diagonal``); a group
    that authors an absolute distance gives every object the same one. A SAND
    grain's physical radius IS its contact skin, so its offset is the locked
    seeding radius (``sand_seeded_radius``).

    The gap is the AUTHORED one. A group's local gap limit lowers an element
    below it where the mesh is finer than the gap, which is decided at build
    on the mesh the solver ingests (``frontend/_contact_gap_limit_.py``), so
    a reader here holds an upper bound on the gap an element is solved at.
    """
    if group.object_type == "SAND":
        from ...models.groups import sand_seeded_radius

        return group.contact_gap * scale, sand_seeded_radius(group) * scale
    if contact_lengths_follow_object_size(group):
        from ..uuid_registry import resolve_assigned

        diagonal = compute_object_bounding_box_diagonal(
            resolve_assigned(assigned)) * scale
        return (diagonal * group.contact_gap_rat,
                diagonal * group.contact_offset_rat)
    return group.contact_gap * scale, group.contact_offset * scale


def _encode_contact_lengths(group, scale: float):
    """A group's ``contact-gap`` and ``contact-offset``, as the decoder takes them.

    Both are per OBJECT in the solver, so a per-uuid dict needs no new
    mechanism below this line, only a value the decoder applies per object.

    A plain float each while the group authors one distance for all its
    objects, and ``{uuid: length}`` over every INCLUDED object once the lengths
    follow each object's size. The dict names every object rather than leaving
    one to a default, because a contact distance has no default that is right
    for an object of unknown size.

    Each object's size is read from its vertices, a step (``steps.drain``) each.
    """
    if not contact_lengths_follow_object_size(group):
        # One distance for the whole group, which does not depend on the
        # object: the resolver never reads its `assigned` on this branch.
        gap, offset = object_contact_lengths(group, None, scale)
        return np.float32(gap), np.float32(offset)
    gaps, offsets = {}, {}
    for assigned in group.assigned_objects:
        if not assigned.included:
            continue
        gap, offset = object_contact_lengths(group, assigned, scale)
        gaps[assigned.uuid] = np.float32(gap)
        offsets[assigned.uuid] = np.float32(offset)
        yield
    return gaps, offsets


def _encode_group_params(context, groups, state, fps, start_frame):
    """Encode per-group material parameters, in steps (``steps.drain``)."""
    from ..uuid_registry import resolve_assigned
    group_params = []
    for group in groups:
        for assigned in group.assigned_objects:
            resolve_assigned(assigned)
        for assigned in group.assigned_objects:
            if assigned.included and not assigned.uuid:
                raise RuntimeError(
                    iface_(
                        "Assigned object '{object}' in group '{group}' has no UUID "
                        "after resolve. All objects must have UUIDs before "
                        "encoding."
                    ).format(object=assigned.name, group=group.name)
                )
        objects = [assigned.name for assigned in group.assigned_objects if assigned.included]
        object_uuids = [assigned.uuid for assigned in group.assigned_objects if assigned.included]
        active_entries = {
            "SOLID": [
                "density",
                "young-mod",
                "poiss-rat",
                "shrink",
                "friction",
                "stitch-stiffness",
                "deformation-damping",
                "contact-gap",
                "contact-offset",
                "contact-gap-limit",
                "plasticity",
                "plasticity-threshold",
                "skin-young-mod",
                "skin-poiss-rat",
                "skin-strain-limit",
                "model",
                "velocity",
                "velocity-schedule",
                "angular-velocity-schedule",
                "angular-velocity-world-schedule",
                "collision-windows",
                "ftetwild",
                "lock-translation",
                "lock-rotation",
                "lock-rotation-prohibit-axis",
                "lock-all-translations",
                "lock-all-rotations",
                "allow-self-intersection",
                "allow-inter-object-intersection",
                "allow-inter-group-intersection",
                "allow-existing-intersection",
                "allow-rest-proximity",
                "force-field-weight",
            ],
            "SHELL": [
                "density",
                "young-mod",
                "poiss-rat",
                "friction",
                "stitch-stiffness",
                "stitch-weld",
                "deformation-damping",
                "bending-damping",
                "contact-gap",
                "contact-offset",
                "contact-gap-limit",
                "strain-limit",
                "ease-rest-shape",
                "bend",
                "bend-warp",
                "bend-weft",
                "warp-scale",
                "weft-scale",
                "shear-limit",
                "shear-scale",
                "shrink-x",
                "shrink-y",
                "pressure",
                "plasticity",
                "plasticity-threshold",
                "bend-plasticity",
                "bend-plasticity-threshold",
                "bend-recovery",
                "bend-creep-max-speed",
                "bend-plasticity-curvature",
                "bend-plasticity-share",
                "bend-friction",
                "bend-friction-range",
                "bend-rest-from-geometry",
                "model",
                "velocity",
                "velocity-schedule",
                "angular-velocity-schedule",
                "angular-velocity-world-schedule",
                "collision-windows",
                "lock-translation",
                "lock-rotation",
                "lock-rotation-prohibit-axis",
                "lock-all-translations",
                "lock-all-rotations",
                "allow-self-intersection",
                "allow-inter-object-intersection",
                "allow-inter-group-intersection",
                "allow-existing-intersection",
                "allow-rest-proximity",
                "force-field-weight",
            ],
            "ROD": [
                # No stitch-stiffness: a rod carries no loose-edge stitch (its
                # edges are the rod), and a merge pair ships its own.
                "density",
                "young-mod",
                "friction",
                "deformation-damping",
                "bending-damping",
                "contact-gap",
                "contact-offset",
                "contact-gap-limit",
                "bend",
                "strain-limit",
                "bend-plasticity",
                "bend-plasticity-threshold",
                "bend-recovery",
                "bend-creep-max-speed",
                "bend-rest-from-geometry",
                "model",
                "length-factor",
                "velocity",
                "velocity-schedule",
                "collision-windows",
                "lock-translation",
                "lock-rotation",
                "lock-rotation-prohibit-axis",
                "lock-all-translations",
                "lock-all-rotations",
                "allow-self-intersection",
                "allow-inter-object-intersection",
                "allow-inter-group-intersection",
                "allow-existing-intersection",
                "allow-rest-proximity",
                "force-field-weight",
            ],
            "STATIC": [
                "contact-gap",
                "contact-offset",
                "contact-gap-limit",
                "friction",
                "soft-constraint",
                "allow-self-intersection",
                "allow-inter-object-intersection",
                "allow-inter-group-intersection",
                "allow-existing-intersection",
                "allow-rest-proximity",
            ],
            "SAND": [
                "sand-particle-mass",
                "sand-friction",
                # grain radius is sent via contact-offset (the grain's skin),
                # so there is no separate sand-grain-radius solver param.
                "contact-gap",
                "contact-offset",
                "velocity",
                "velocity-schedule",
                "collision-windows",
                "lock-translation",
                "lock-rotation",
                "lock-rotation-prohibit-axis",
                "lock-all-translations",
                "lock-all-rotations",
                "allow-self-intersection",
                "allow-inter-object-intersection",
                "allow-inter-group-intersection",
                "force-field-weight",
            ],
            "PDRD": [
                "density",
                "restitution",
                "friction",
                "contact-gap",
                "contact-offset",
                "contact-gap-limit",
                "model",
                "hinge",
                "velocity",
                "velocity-schedule",
                "angular-velocity-schedule",
                "angular-velocity-world-schedule",
                "collision-windows",
                "lock-translation",
                "lock-rotation",
                "lock-rotation-prohibit-axis",
                "lock-all-translations",
                "lock-all-rotations",
                "allow-self-intersection",
                "allow-inter-object-intersection",
                "allow-inter-group-intersection",
                "allow-existing-intersection",
                "allow-rest-proximity",
                "force-field-weight",
            ],
        }
        model_map = {
            "ARAP": "arap",
            "STABLE_NEOHOOKEAN": "snhk",
            "BARAFF_WITKIN": "baraff-witkin",
            "PDRD": "pdrd",
        }
        if group.object_type == "SOLID":
            model = group.solid_model
        elif group.object_type == "SHELL":
            model = group.shell_model
            # The SHELL picker does not offer Stable NeoHookean, yet a
            # `.blend` or profile saved with it still loads the identifier.
            # Running any other model in its place would ship something the
            # artist did not author, so it is refused by name.
            from ...models.groups import withdrawn_shell_model_refusal

            refusal = withdrawn_shell_model_refusal(group)
            if refusal is not None:
                raise ValueError(refusal)
        elif group.object_type == "ROD":
            model = group.rod_model
        elif group.object_type == "PDRD":
            model = "PDRD"
        else:
            model = "N/A"
        # `to_solver_value` carries the percent-to-fraction conversion and both
        # conditions that switch strain limiting off, so the static value, a
        # sampled keyframe and a map target agree on all three.
        strain_limit = np.float32(
            _solver_value_or_zero(group, "strain-limit", group.strain_limit_percent)
        )

        # What a fold keeps: past an angle at each edge, or past a curvature,
        # which means the same whatever the size of the mesh.
        bend_curvature = 0.0
        if keeps_folds(group):
            bend_plasticity, bend_threshold = KEEP_FOLDS_RATE, 0.0
            # A length in the scene like the contact gap, so scaled like it.
            bend_curvature = 1.0 / (group.fold_radius * resolve_world_scaling(state))
        else:
            bend_plasticity = _solver_value_or_zero(group, "bend-plasticity", group.bend_plasticity)
            bend_threshold = _solver_value_or_zero(
                group, "bend-plasticity-threshold", group.bend_plasticity_threshold)

        if group.object_type == "SOLID":
            density = np.float32(group.solid_density)
            young_modulus = np.float32(group.solid_young_modulus)
            poisson_ratio = np.float32(group.solid_poisson_ratio)
        elif group.object_type == "SHELL":
            density = np.float32(group.shell_density)
            young_modulus = np.float32(group.shell_young_modulus)
            poisson_ratio = np.float32(group.shell_poisson_ratio)
        elif group.object_type == "ROD":
            density = np.float32(group.rod_density)
            young_modulus = np.float32(group.rod_young_modulus)
            poisson_ratio = np.float32(0.0)  # Rod objects don't use Poisson's ratio
        elif group.object_type == "PDRD":
            # Volumetric density; mass is density times enclosed
            # mesh volume, distributed over surface vertices by area
            # weighting downstream. Young/Poisson are placeholders so
            # the per-face param expansion stays key-compatible with
            # shells; the solver gates on `Model::Pdrd` and never
            # consumes them.
            density = np.float32(group.pdrd_density)
            young_modulus = np.float32(0.0)
            poisson_ratio = np.float32(0.0)
        else:  # STATIC
            density = np.float32(1000.0)  # Default density for static
            young_modulus = np.float32(100000.0)  # Default young modulus for static
            poisson_ratio = np.float32(0.35)  # Default Poisson ratio for static

        # The solver consumes "young-mod" as a density-normalized value (Pa/rho).
        # `to_solver_value` owns that conversion, so a map target and a sampled
        # keyframe reach the solver in the same units this value does. PDRD and
        # STATIC carry a placeholder stiffness and no density property, so the
        # conversion leaves them alone.
        young_modulus = np.float32(
            _solver_value_or_zero(group, "young-mod", young_modulus)
        )

        if group.object_type == "SAND" and allowance_enabled(
                group, EXISTING_ALLOWANCE):
            # Refused rather than dropped: a SAND group is never offered this
            # allowance, so one that carries it came from a script or an older
            # file, and shipping without it would start a scene the artist
            # expects to tolerate an overlap that the solver will refuse.
            raise ValueError(
                iface_(
                    "Group '{group}': Allow Existing Intersections is not "
                    "supported on sand, whose grains overlapping at the start are "
                    "not exempted from contact. Turn it off on this group."
                ).format(group=group.name)
            )
        if group.object_type == "SAND" and group.allow_rest_proximity:
            # Refused for the reason Allow Existing Intersections is above.
            raise ValueError(
                iface_(
                    "Group '{group}': Allow Rest Proximity is not supported on "
                    "sand, whose grains form no element the scene-build check "
                    "could find. Set it to 0 on this group."
                ).format(group=group.name)
            )
        if group.object_type == "SAND":
            # The group ships one grain radius as its contact offset
            # (`object_contact_lengths`), so every grain must share it.
            from ...models.groups import sand_radius_conflict

            radii = sand_radius_conflict(group)
            if radii is not None:
                listed = ", ".join(f"'{name}' at {radius:g}" for name, radius in radii)
                raise ValueError(
                    iface_(
                        "Group '{group}': its grains were converted at different "
                        "radii ({listed}), and a SAND group is solved at one. "
                        "Convert them at one radius or split the group."
                    ).format(group=group.name, listed=listed)
                )

        # World-space lengths, scaled like the geometry: the solver shrinks
        # the mesh by world_scaling on ingest (and collider thickness with it).
        # A float each, or a per-uuid dict when the lengths follow each
        # object size. See `_encode_contact_lengths`.
        contact_gap_value, contact_offset_value = yield from _encode_contact_lengths(
            group, resolve_world_scaling(state),
        )

        # A tracked captured deformation streams the rest shape of every
        # element every frame and plasticity creeps it every step, so no
        # plastic group may sit beside a tracking pin, on its own group or on
        # another: refused here by name rather than one of them dropped in
        # silence.
        conflict = rest_shape_plasticity_conflict(group, groups)
        if conflict is not None:
            owner, pin = conflict
            if owner is group:
                raise ValueError(
                    iface_(
                        "Group '{group}' has Plasticity on, and pin '{pin}' tracks "
                        "its captured rest shape (Track Rest-Pose Deformation). "
                        "The tracked rest shape replaces the rest shape of every "
                        "object each frame, which would erase the plastic creep, "
                        "so turn one of them off."
                    ).format(group=group.name, pin=pin.name)
                )
            raise ValueError(
                iface_(
                    "Group '{group}' has Plasticity on, and pin '{pin}' tracks "
                    "group '{other_group}''s captured rest shape (Track Rest-Pose "
                    "Deformation). The tracked rest shape replaces the rest shape "
                    "of every object each frame, which would erase the plastic "
                    "creep, so turn one of them off."
                ).format(group=group.name, pin=pin.name, other_group=owner.name)
            )

        refusal = woven_model_refusal(group)
        if refusal is not None:
            raise ValueError(refusal)

        # Ease In rewrites every rest shape of the scene while cloth eases, so
        # nothing else may; said once, over the group that has it on.
        clash = ease_in_conflict(groups) if eases_in(group) else None
        if clash is not None:
            _, kind, other, detail = clash
            raise ValueError({
                "PLASTICITY": iface_(
                    "Group '{group}' has Ease In on, and group '{other_group}' has "
                    "Plasticity. Both rewrite the rest shape, so turn one of them off."),
                "TRACKING": iface_(
                    "Group '{group}' has Ease In on, and pin '{detail}' of group "
                    "'{other_group}' tracks its captured rest shape (Track Rest-Pose "
                    "Deformation). Both rewrite the rest shape, so turn one of them off."),
                "SHAPE_KEYS": iface_(
                    "Group '{group}' has Ease In on, and the rest shape of '{detail}' in "
                    "group '{other_group}' follows its shape-key mix. Both rewrite the rest "
                    "shape. Turn off Ease In, or set that Rest Shape to Starting Pose."),
            }[kind].format(group=group.name, other_group=other.name, detail=detail))

        params = {
            "model": str(model_map.get(model, "unknown")),
            "density": density,
            "young-mod": young_modulus,
            "poiss-rat": poisson_ratio,
            "friction": np.float32(group.friction),
            # A PDRD body's coefficient of restitution against the invisible
            # walls; the strip loop keeps it for PDRD groups only.
            "restitution": np.float32(
                group.pdrd_restitution if group.object_type == "PDRD" else 0.0),
            # SAND (granular) material params; the strip loop below keeps
            # them only for SAND groups via the "SAND" allowlist entry.
            # Particle mass is authored in grams on the UI and shipped to the
            # solver in kilograms (SI), like the rest of the solver's units.
            "sand-particle-mass": np.float32(group.sand_particle_mass * 1e-3),
            "sand-friction": np.float32(group.sand_friction),
            "stitch-stiffness": np.float32(group.stitch_stiffness),
            "stitch-weld": np.float32(1.0 if group.stitch_weld else 0.0),
            "deformation-damping": np.float32(group.deformation_damping),
            "bending-damping": np.float32(group.bending_damping),
            "contact-gap": contact_gap_value,
            "contact-offset": contact_offset_value,
            # The share of the room between mesh neighbors the gap may take.
            # The strip loop below keeps it for every type but SAND, and the
            # frontend lowers each element's gap to it. A plain float rather
            # than the float32 its neighbors are: the frontend refuses a
            # fraction outside 0.01 to 0.5, and float32(0.01) is below 0.01.
            "contact-gap-limit": contact_gap_limit_fraction(group),
            "bend": np.float32(group.bend),
            # Directional bending stiffnesses added on top of `bend`. Both
            # default to 0.0, which adds nothing, so a group that leaves them
            # alone reaches the solver exactly as it did before.
            "bend-warp": np.float32(group.bend_warp),
            "bend-weft": np.float32(group.bend_weft),
            # Factors on a woven membrane; 1.0 each is the plain material.
            "warp-scale": np.float32(group.warp_scale),
            "weft-scale": np.float32(group.weft_scale),
            "shear-scale": np.float32(
                to_solver_value(group, "shear-ratio", group.shear_ratio) if gate_open(group, "shear-ratio") else 1.0),
            # Intersection allowances (issue #138). Float-encoded booleans,
            # like bend-rest-from-geometry. The pairs they name get no contact
            # force, no CCD filter and no report at the scene-build check or
            # at any solver intersection scan, so they pass through freely.
            #
            # A scalar when the allowance reaches every object of the group,
            # a per-uuid dict when it has been narrowed to a subset. See
            # `_encode_intersection_allowance`.
            "allow-self-intersection": _encode_intersection_allowance(
                group, SELF_ALLOWANCE, object_uuids),
            "allow-inter-object-intersection": _encode_intersection_allowance(
                group, INTER_OBJECT_ALLOWANCE, object_uuids),
            "allow-inter-group-intersection": _encode_intersection_allowance(
                group, INTER_GROUP_ALLOWANCE, object_uuids),
            # Allow Existing Intersections: the pairs this object STARTS
            # intersecting with are linked at the scene-build check and stay
            # out of contact for the run; nothing else is exempted.
            "allow-existing-intersection": _encode_intersection_allowance(
                group, EXISTING_ALLOWANCE, object_uuids),
            # Allow Rest Proximity: the checkbox's distance while it is on, a
            # world-space length scaled by the World Scale like the contact gap
            # and offset, and 0 while it is off. The pairs that start closer
            # than the mean of the two sides' values are linked at the
            # scene-build check as an existing intersection is. 0 links nothing.
            "allow-rest-proximity": np.float32(
                group.rest_proximity_distance * resolve_world_scaling(state)
                if group.allow_rest_proximity else 0.0),
            # The scene force field's scale on this group's objects (issues
            # #151 and #114): 1.0 applies it as authored, 0.0 opts out.
            "force-field-weight": np.float32(group.force_field_weight),
            "shrink": np.float32(group.shrink),
            # A solid's skin (issue #169): the surface's own stretch stiffness
            # in pascals, NOT divided by density (the solver divides by the
            # face's density itself). Off ships 0.0, which is no skin; the
            # strip loop keeps both keys for SOLID groups only.
            #
            # Credit: Shape-shifting soft bodies were requested by
            # PhysicalTesting (GitHub discussion #168), who then reported
            # collapsing tetrahedra under them (GitHub issue #172).
            "skin-young-mod": np.float32(
                group.skin_young_modulus if group.enable_skin else 0.0),
            "skin-poiss-rat": np.float32(group.skin_poisson_ratio),
            # The skin's own strain limit (a fraction on the wire, like
            # `strain-limit`): 0.0 is no limit, and only a skin has one.
            # Credit: Fancy2424 asked for a strain limit on the skin
            # (GitHub issue #169).
            "skin-strain-limit": np.float32(
                group.skin_strain_limit_percent / 100.0
                if group.enable_skin and group.enable_skin_strain_limit else 0.0),
            "shrink-x": np.float32(group.shrink_x),
            "shrink-y": np.float32(group.shrink_y),
            "strain-limit": strain_limit,
            "shear-limit": np.float32(_solver_value_or_zero(group, "shear-limit", group.shear_limit_degrees)),
            # A start past the limit eases onto the flat pattern.
            "ease-rest-shape": np.float32(1.0 if eases_in(group) else 0.0),
            "pressure": np.float32(_solver_value_or_zero(group, "pressure", group.inflate_pressure)),
            "plasticity": np.float32(_solver_value_or_zero(group, "plasticity", group.plasticity)),
            "plasticity-threshold": np.float32(_solver_value_or_zero(group, "plasticity-threshold", group.plasticity_threshold)),
            "bend-plasticity": np.float32(bend_plasticity),
            "bend-plasticity-threshold": np.float32(bend_threshold),
            "bend-recovery": np.float32(_solver_value_or_zero(group, "bend-recovery", group.bend_recovery)),
            "bend-creep-max-speed": np.float32(
                _solver_value_or_zero(group, "bend-creep-max-speed", group.bend_creep_max_speed)),
            "bend-plasticity-curvature": np.float32(bend_curvature),
            "bend-plasticity-share": np.float32(to_solver_value(group, "bend-plasticity-share", group.fold_share) if keeps_folds(group) else 1.0),
            "bend-friction": np.float32(_solver_value_or_zero(group, "bend-friction", group.bend_friction)),
            "bend-friction-range": np.float32(group.bend_friction_range),
            "bend-rest-from-geometry": np.float32(1.0 if group.bend_rest_angle_source == "FROM_GEOMETRY" else 0.0),
            "length-factor": np.float32(group.length_factor),
            # Per-object dicts key on UUID so the decoder looks up the
            # right entry even if the Blender object was renamed between
            # transfer and simulation. pin_config already uses UUID.
            # Translational overwrite is emitted only for keyframes whose
            # "Enable Translational Velocity Overwrite" box is checked, so a
            # pure-spin keyframe does not zero the translation.
            "velocity": {
                assigned.uuid: _initial_translational_velocity(
                    assigned, start_frame, resolve_time_scale(state),
                )
                for assigned in group.assigned_objects
                if assigned.included
            },
            # Credit: Velocity override for static and rigid objects was
            # requested by SuvrangshuBarua (GitHub issue #76).
            "velocity-schedule": {
                assigned.uuid: [
                    (
                        frame_to_time(kf.frame, fps, start_frame),
                        _swap_axes(_normalize_and_scale(
                            kf.direction,
                            # Animation m/s -> physical (see resolve_time_scale).
                            kf.speed * resolve_world_scaling(state) * resolve_time_scale(state),
                            iface_(
                                "The velocity keyframe at frame {frame} of "
                                "'{object}'"
                            ).format(
                                frame=kf.frame,
                                object=assigned.name,
                            ),
                        )),
                    )
                    for kf in assigned.velocity_keyframes
                    if kf.frame > start_frame and kf.enable_translational
                ]
                for assigned in group.assigned_objects
                if assigned.included
            },
            # Principal-axis angular (spin) overwrite. ALL keyframes (incl.
            # the starting frame -> t=0) go through the schedule so the spin
            # axis is resolved dynamically by the solver from the live
            # geometry; each
            # entry is (t, pca_index, speed_rad). No axis-swap: a pca_index
            # carries no frame, and the axis is resolved in solver space.
            # Angular overwrite splits by axis mode. Principal axes (PC1-3)
            # carry a pca_index that the solver resolves to a world axis from
            # the live geometry each firing. World X/Y/Z and Custom are fixed
            # directions, pre-resolved here into a world-space ω vector (axis
            # swapped Blender->solver, scaled by the speed in rad/s).
            "angular-velocity-schedule": {
                assigned.uuid: [
                    (
                        max(0.0, frame_to_time(kf.frame, fps, start_frame)),
                        _ANGULAR_PCA_INDEX[kf.angular_axis],
                        # Animation rad/s -> physical (see resolve_time_scale).
                        float(np.radians(kf.angular_speed)) * resolve_time_scale(state),
                    )
                    for kf in assigned.velocity_keyframes
                    if kf.enable_angular and kf.angular_speed != 0.0
                    and kf.angular_axis in _ANGULAR_PCA_INDEX
                ]
                for assigned in group.assigned_objects
                if assigned.included
            },
            "angular-velocity-world-schedule": {
                assigned.uuid: [
                    (
                        max(0.0, frame_to_time(kf.frame, fps, start_frame)),
                        # Animation rad/s -> physical (see resolve_time_scale),
                        # as the principal-axis schedule above.
                        _swap_axes(_normalize_and_scale(
                            _angular_axis_blender_vector(kf),
                            np.radians(kf.angular_speed) * resolve_time_scale(state),
                            iface_(
                                "The angular velocity keyframe at frame {frame} of "
                                "'{object}'"
                            ).format(
                                frame=kf.frame,
                                object=assigned.name,
                            ),
                        )),
                    )
                    for kf in assigned.velocity_keyframes
                    if kf.enable_angular and kf.angular_speed != 0.0
                    and kf.angular_axis not in _ANGULAR_PCA_INDEX
                ]
                for assigned in group.assigned_objects
                if assigned.included
            },
            # Per-object tetrahedralizer kwargs keyed by UUID (mirrors
            # "velocity"). Empty for default fTetWild objects; the decoder
            # peeks this at populate time to pick each mesh's backend.
            "ftetwild": {
                assigned.uuid: kw
                for assigned in group.assigned_objects
                if assigned.included and (kw := _encode_obj_tet_kwargs(assigned))
            },
            # Spring stiffness holding each collider vertex to its animated
            # position, keyed by UUID (mirrors "ftetwild": the decoder peeks it
            # at populate time, since a pin's pull weight is not an object
            # param and cannot go through param.set). The group-level value is
            # broadcast per object. Absent means exact pins, so an unchecked
            # group sends nothing. Riding the PARAM payload rather than DATA is
            # deliberate: retuning the stiffness then re-sends kilobytes of
            # parameters instead of the whole mesh dataset.
            "soft-constraint": _encode_soft_constraint(group),
            "collision-windows": {
                assigned.uuid: _encode_collision_windows(
                    group, assigned, fps, start_frame,
                )
                for assigned in group.assigned_objects
                if assigned.included
            } if group.use_collision_windows else {},
            # PDRD hinge: per-UUID principal-axis index (0/1/2), set per
            # assigned object (each body can be hinged on its own axle).
            # Only hinge-enabled objects appear; the decoder turns each entry
            # into an Object.hinge(axis) call. Empty = no hinged bodies.
            "hinge": {
                assigned.uuid: int(assigned.pdrd_hinge_axis)
                for assigned in group.assigned_objects
                if assigned.included
                and getattr(assigned, "pdrd_hinge_enable", False)
            } if group.object_type == "PDRD" else {},
            # Lock Translation: per-UUID normalized world-space axis (solver
            # space, direction only, no world scaling), set per assigned
            # object. Only enabled objects appear; the decoder turns each
            # entry into an Object.lock_translation(*axis) call. An
            # all-axes lock names no axis and the axis encoder refuses a
            # zero-length one, so such an object is OMITTED here and
            # carried by "lock-all-translations" below: one lock state, one
            # spelling on the wire. Empty therefore means no object is
            # LINE-locked, which is not the same as no object being locked.
            "lock-translation": {
                assigned.uuid: _encode_lock_translation_axis(assigned)
                for assigned in group.assigned_objects
                if assigned.included
                and getattr(assigned, "lock_translation_enable", False)
                and not getattr(assigned, "lock_translation_all", False)
            },
            # Lock All Translations: per-UUID bool, set for every
            # translation-lock-enabled object. True pins the center of mass
            # to its initial POINT (three rows) and is the only entry such
            # an object has, since it appears in no axis dict; False is the
            # line lock whose axis sits in "lock-translation" above. A mode
            # rather than a direction, so it goes through neither the axis
            # swap nor world scaling. Empty = no object in this group has
            # Lock Translation enabled at all.
            "lock-all-translations": {
                assigned.uuid: bool(getattr(assigned, "lock_translation_all", False))
                for assigned in group.assigned_objects
                if assigned.included
                and getattr(assigned, "lock_translation_enable", False)
            },
            # Lock Rotation: per-UUID normalized world-space axis (solver
            # space, direction only, no world scaling), set per assigned
            # object. Independent of "lock-translation" above: an object
            # may appear in either dict, both, or neither. Only enabled
            # objects appear; the decoder turns each entry into an
            # Object.lock_rotation(*axis) call. An all-axes lock is
            # OMITTED here for the same reason it is omitted from
            # "lock-translation", so empty means no object is locked to a
            # single AXIS, not that every object rotates freely.
            "lock-rotation": {
                assigned.uuid: _encode_lock_rotation_axis(assigned)
                for assigned in group.assigned_objects
                if assigned.included
                and getattr(assigned, "lock_rotation_enable", False)
                and not getattr(assigned, "lock_rotation_all", False)
            },
            # Lock Rotation mode: per-UUID bool, set only for the objects
            # that appear in "lock-rotation" above. False (default) keeps
            # the axis a whitelist (only rotation about it is allowed);
            # True flips it to a blacklist (rotation about it is
            # forbidden, the perpendicular plane stays free instead).
            # The decoder passes this to Object.lock_rotation alongside
            # the axis from "lock-rotation", so an all-axes lock, which
            # has no axis to pair with, is omitted from both.
            "lock-rotation-prohibit-axis": {
                assigned.uuid: bool(assigned.lock_rotation_prohibit_axis)
                for assigned in group.assigned_objects
                if assigned.included
                and getattr(assigned, "lock_rotation_enable", False)
                and not getattr(assigned, "lock_rotation_all", False)
            },
            # Lock All Rotations: per-UUID bool, set for every
            # rotation-lock-enabled object. True forbids net rotation about
            # every axis (three rows) and is the only entry such an object
            # has, appearing in neither "lock-rotation" nor its mode dict;
            # False is one of the two per-axis modes those two carry. A mode
            # rather than a direction, so it goes through neither the axis
            # swap nor world scaling. Empty = no object in this group has
            # Lock Rotation enabled at all.
            "lock-all-rotations": {
                assigned.uuid: bool(getattr(assigned, "lock_rotation_all", False))
                for assigned in group.assigned_objects
                if assigned.included
                and getattr(assigned, "lock_rotation_enable", False)
            },
        }
        obj_type = group.object_type
        del_keys = []
        for key in params:
            if key not in active_entries.get(obj_type, []):
                del_keys.append(key)
        for key in del_keys:
            del params[key]
        group_params.append((params, objects, object_uuids))

    return group_params


@member_index()
def _encode_cross_stitch(context):
    """The stitch of every merge pair and tack, or a refusal naming the one that
    cannot ship.

    A pair ``merge_pair_problem`` finds fault with is refused, never skipped:
    a skipped pair is a seam the artist authored that silently fails to form.
    """
    from ...mesh_ops.merge_ops import (
        _member_types, merge_pair_problem, pair_bends, pair_label, pair_welds,
    )
    from ...mesh_ops.seam_ops import read_seams
    from ...mesh_ops.tack_ops import encoded
    from ...mesh_ops import trim_ops
    from .. import seam_joins

    scene = context.scene
    state = get_addon_data(scene).state
    # The seams that weld once closed go first: the solver's report names a seam
    # by its place (core/seam_joins.py).
    joined, result = [], []
    # Read once: it walks every object of every group.
    member_types = _member_types(scene)
    for pair in state.merge_pairs:
        problem = merge_pair_problem(scene, pair, member_types)
        if problem is not None:
            raise ValueError(iface_("Merge pair {pair}: {problem}.").format(pair=pair_label(pair), problem=problem))
        data = json.loads(pair.cross_stitch_json)
        # Upgrade 4-wide rows [si, t0, t1, t2] / [ws, a, b, c] to the 6-wide
        # barycentric-barycentric layout with a degenerate source
        # [si, si, si] / [1, 0, 0]. The validator refuses a 4-wide pair with a
        # SOLID side, which needs the points 4-wide rows never carried.
        ind = data["ind"]
        w = data["w"]
        if len(ind[0]) == 4:
            data["ind"] = [[r[0], r[0], r[0], r[1], r[2], r[3]] for r in ind]
            data["w"] = [[1.0, 0.0, 0.0, x[1], x[2], x[3]] for x in w]
        source_points = data.get("source_points")
        if source_points:
            data["source_points"] = [_to_solver(point) for point in source_points]
        target_points = data.get("target_points")
        if target_points:
            data["target_points"] = [_to_solver(point) for point in target_points]
        data["stitch_stiffness"] = float(pair.stitch_stiffness)
        data["weld"] = pair_welds(scene, pair, member_types)
        data["bend"] = pair_bends(scene, pair, member_types)
        joins, welded = data.pop("joined_rows", []), data.pop("welded_rows", None)
        for index, rows in joins:
            seam = read_seams(pair)[index]
            if seam_joins.waits(scene, seam):
                raise ValueError(iface_("Seam '{seam}': {why}").format(
                    seam=seam["name"], why=iface_("Turn on Sew First, so that the seams can close")))
            joined.append({**_rows_of(data, rows), "join": True, **_angles(data, rows, [seam])})
        if welded and not data["weld"]:
            result.append(_welded_entry(pair, _rows_of(data, welded)))
        apart = set(welded or ()).union(*(rows for _index, rows in joins))
        if apart and not data["weld"]:
            data = _rows_of(data, sorted(set(range(len(data["ind"]))) - apart))
            if not data["ind"]:
                continue
        result += _by_fold(pair, data) if data["bend"] else [data]
    return joined + result + encoded(scene) + trim_ops.encoded(scene)


def _welded_entry(pair, data) -> dict:
    """The stitch *data* of the welded seams of a pair. Where one of them folds
    it carries an angle per row, in one entry: the edges between the rows of
    two entries would not fold."""
    from ...mesh_ops.seam_ops import read_seams

    seams = [seam for seam in read_seams(pair) if seam.get("welded")]
    return {**data, "weld": True, "bend": False, **_angles(data, range(len(data["ind"])), seams)}


def _angles(data, rows, seams) -> dict:
    """The angle of each of the rows *rows* of the stitch *data*, which *seams*
    hold; nothing where none of them folds."""
    if not any(seam["fold_angle"] for seam in seams):
        return {}
    part = _rows_of(data, rows)
    return {"bend_angle": [float(x) for x in seam_fold.row_folds(part["ind"], part["w"], seams)]}


def _rows_of(data, rows) -> dict:
    """The stitch *data* with the rows *rows* alone."""
    part = dict(data)
    for key in ("ind", "w", "source_points", "target_points", "layers"):
        if data.get(key):
            part[key] = [data[key][k] for k in rows]
    return part


def _by_fold(pair, data) -> list:
    """The stitch *data* of a pair that bends across its seams, one entry per
    fold: an entry carries one angle, and a flat one none."""
    from ...mesh_ops.seam_ops import read_seams

    seams = read_seams(pair)
    if not any(seam["fold_angle"] for seam in seams):
        return [data]
    folds = seam_fold.row_folds(data["ind"], data["w"], seams)
    result = []
    for fold in np.unique(folds):
        rows = np.flatnonzero(folds == fold)
        part = dict(data)
        for key in ("ind", "w", "source_points", "target_points"):
            if data.get(key):
                part[key] = [data[key][k] for k in rows]
        if fold:
            part["bend_angle"] = float(fold)
        result.append(part)
    return result


@vertex_group_reads()
def _build_param_dict(context) -> dict:
    """:func:`_param_dict_steps` run to its end."""
    return drain(_param_dict_steps(context))


def _pin_reads_steps(groups):
    """The pinned vertex groups of the groups' objects, read in steps before
    the pins are asked about (``utils.pin_group_reads_steps``)."""
    from ..uuid_registry import resolve_assigned

    for group in groups:
        for assigned in group.assigned_objects:
            if assigned.included:
                yield from pin_group_reads_steps(resolve_assigned(assigned))


def _param_dict_steps(context):
    """Assemble the parameter dict that ``encode_param`` serializes.

    Factored out so ``compute_param_hash`` and ``encode_param_with_hash``
    can derive a stable fingerprint from the same source-of-truth dict.
    Both call sites must see identical content; the "Update Params"
    button's enabled state depends on the fingerprint matching what the
    server computed on the last upload.
    """
    scene = context.scene
    state = get_addon_data(scene).state
    groups = [group for group in iterate_object_groups(scene) if group.active]

    # A curve on an add-on property the encoder does not sample is refused
    # before anything is read. That is also what makes every setting below a
    # value that cannot move with the playhead unless it is sampled.
    refuse_unsampled_curves(scene)

    # Evaluate the whole param tree at the starting frame, matching the data
    # encoder (_build_obj_data). EVERYTHING the payload reads belongs inside
    # this block, not only the geometry-derived encodings (the per-object
    # bounding-box diagonal that scales contact-gap / contact-offset, a
    # material map's ATTRIBUTE source read off the evaluated mesh): the frame
    # rate, the starting frame, Time Scale, the invisible colliders and every
    # static setting are read here too, so the payload and its hash are the
    # same wherever the artist parked the playhead. Outside it, a value would
    # track the current timeline frame and drift from what the server stored at
    # upload. The inner keyframe samplers (_encode_pin_config /
    # _encode_dyn_params / the F-curve samplers) save and restore their own
    # frame, so nesting them here is safe.
    with evaluate_at_start_frame(context, state):
        # Solver-fps (Time Scale applied): every frame->seconds conversion
        # below, and the "fps" param itself, must use the scaled rate so the
        # whole schedule re-interprets time coherently.
        fps = resolve_solver_fps(state)
        time_scale = resolve_time_scale(state)
        start_frame = resolve_start_frame(state)
        # The block moved the playhead to the starting frame it resolved on
        # entry; resolving it again here must name the same frame, or the
        # starting frame itself depends on the playhead.
        assert scene.frame_current == start_frame, (
            f"the param encode is evaluating frame {scene.frame_current}, "
            f"but the starting frame resolves to {start_frame}"
        )
        # A collider's capture rides in the geometry, which Update Params
        # leaves on the server, so a capture the new parameters no longer
        # line up with is refused here as well as at Transfer.
        from .capture_refusal import static_captures_refusal_steps
        why = yield from static_captures_refusal_steps(context, groups, start_frame)
        if why:
            raise ValueError(why)
        yield
        yield from _pin_reads_steps(groups)
        scene_params = _encode_scene_params(context, state, fps)
        group_params = yield from _encode_group_params(context, groups, state, fps, start_frame)
        yield
        follow_tracks = yield from track_steps(context, groups, state, start_frame)
        pin_config = yield from _encode_pin_config_steps(
            context, groups, state, fps, start_frame, follow_tracks)
        yield
        cross_stitch = _encode_cross_stitch(context)
        check_welds(groups, cross_stitch)
        # Scene settings the artist keyframed, sampled from their own
        # F-curves. This is the authoring path; `_encode_dyn_params` reads the
        # addon's legacy keyframe list and stays only until every saved scene
        # has been migrated off it. A key present in both is taken from the
        # F-curve, because that is the one the artist can see on the timeline.
        dyn_param = _encode_dyn_params(state, fps, start_frame)
        dyn_param.update(
            encode_scene_param_anim(state, fps, start_frame, int(state.frame_count))
        )
        yield
        # Material sliders the artist keyframed, sampled across the solve's
        # frame range. Times are shared by the whole scene so the solver reads
        # one times.bin; the per-group values ride along with that group's
        # params. The maps are encoded first: a map keyed over time needs its
        # own times represented on the shared keyframe axis, which
        # `encode_param_anim` picks.
        spatial, map_schedules = yield from encode_material_map_steps(
            context, groups, fps, start_frame
        )
        yield
        anim_times, anim_by_group = encode_param_anim(
            state, groups, fps, start_frame, int(state.frame_count), map_schedules
        )
        yield
        ic = _encode_invisible_colliders(state, fps, start_frame)
        force_field = yield from _encode_force_field(
            context, groups, state, start_frame, int(state.frame_count), fps
        )
        fluid_sim = yield from fluid_sim_steps(
            context, groups, state, start_frame, int(state.frame_count), fps
        )

    result = {
        "scene": scene_params,
        # TOP-LEVEL on purpose, not inside scene_params: apply_to_session
        # forwards every scene key to session.param.set, which would demand
        # a params.rs whitelist entry and pollute param.toml. The decoder
        # reads this to convert authored animation rates (a SPIN op's
        # degrees per animation second in the DATA payload) to solver rates.
        "time_scale": time_scale,
        "group": group_params,
        "pin_config": pin_config,
    }
    if cross_stitch:
        result["cross_stitch"] = cross_stitch
    if dyn_param:
        result["dyn_param"] = dyn_param
    if force_field is not None:
        result["force_field"] = force_field
    if fluid_sim is not None:
        result["fluid_sim"] = fluid_sim

    if anim_times:
        result["param_anim_times"] = anim_times
        # `_encode_group_params` appends exactly one entry per group with no
        # skips, so the two lists are positionally aligned; zip rather than a
        # uuid lookup keeps that assumption in one place, and the assert makes
        # it fail loudly if a skip is ever added.
        assert len(group_params) == len(groups), (
            f"group_params has {len(group_params)} entries for {len(groups)} "
            "groups; the animated-material attach below assumes one each"
        )
        for group, (params_dict, _objects, _uuids) in zip(groups, group_params):
            series = anim_by_group.get(group.uuid)
            if series:
                params_dict["param-anim"] = series
    # Spatial material maps, attached to their group the same way the animated
    # schedules are. Per object inside, because the weights are per vertex and
    # a group can hold several objects.
    if spatial:
        for group, (params_dict, _objects, _uuids) in zip(groups, group_params):
            series = spatial.get(group.uuid)
            if series:
                params_dict["material-maps"] = series
    factors = yield from encode_material_factor_steps(scene, groups)
    for group, (params_dict, _objects, _uuids) in zip(groups, group_params):
        if group.uuid in factors:
            params_dict["material-factors"] = factors[group.uuid]

    if ic:
        result["invisible_colliders"] = ic
    return result


def encode_param(context) -> bytes:
    # CBOR envelope on the wire. See blender_addon/core/encoder/cbor_encode.py.
    from .cbor_encode import dumps_envelope
    return dumps_envelope("Param", _build_param_dict(context))


def encode_param_with_hash(context) -> tuple[bytes, str]:
    """Encode the param tree and hash the encoded bytes in one pass.

    Avoids the build-twice cost of calling ``encode_param`` then
    ``compute_param_hash`` separately. ``_build_param_dict`` produces a fixed
    dict-insertion order and ``cbor2.dumps`` preserves it, so the
    digest of the bytes (``payload_digest``) is stable across runs.
    """
    with vertex_group_reads():
        return drain(encode_param_steps(context))


def encode_param_steps(context):
    """``(encoded, hash)`` of the parameters, in steps (``steps.drain``). Run
    inside ``vertex_group_reads``, or a slice at a time by the staged
    operators, which hold the reads only while a slice runs."""
    from .cbor_encode import dumps_envelope_steps, payload_digest_steps
    tree = yield from _param_dict_steps(context)
    encoded = yield from dumps_envelope_steps("Param", tree)
    digest = yield from payload_digest_steps(encoded)
    return encoded, digest


def compute_param_hash(context) -> str:
    """Stable hash of the current parameter set.

    Hashes the same CBOR bytes that ``encode_param`` produces, so the
    upload-time hash and the click-time drift hash always agree.
    """
    from .cbor_encode import dumps_envelope, payload_digest
    return payload_digest(dumps_envelope("Param", _build_param_dict(context)))
