# File: panels.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import os

import bpy  # pyright: ignore

from bpy.types import Panel  # pyright: ignore
from ...i18n.text import iface_
from .force_field_status import draw_hint, draw_wrapped

from ...core.utils import get_category_name
from ...core.selection import selected_objects, active_object, mode as context_mode, edit_object as context_edit_object
from ...models.groups import (
    CONTACT_GAP_LIMIT_TYPES,
    GROUP_TYPE_ICONS,
    get_addon_data,
    has_addon_data,
    pair_supports_cross_stitch,
    pair_supports_weld,
)
from ..profile_selection import draw_refusal
from ..state import iterate_active_object_groups
from . import status_notes
from .removed_pins import draw_removed_pins
from .list_buttons import can_move, can_remove
from ...core.uuid_registry import with_object_index
from .utils import assigned_resolver, get_assigned_by_selection_uuid
from ...models.material_locks import is_locked, lock_name
from ...models.material_maps import cut_from_pattern, keeps_folds


def _profile_path_exists(path: str) -> bool:
    # Asked on every redraw rather than remembered: Save creates the file at
    # a path the row has already been drawn for, and a file can be deleted or
    # created outside Blender, so a remembered answer goes stale. A stat opens
    # no file, so it costs no antivirus scan.
    return bool(path) and os.path.isfile(bpy.path.abspath(path))


def _draw_profile_row(row, owner, kind, prefix, group_index=None):
    """Draw a profile row for *owner*'s ``<kind>_profile_path``: the profile
    dropdown with Open, Clear, Reload and Save when the file exists, else Open
    Profile and Save. The operators are ``<prefix>.<verb>_<kind>_profile``;
    each is pointed at *group_index* when one is given."""
    def button(verb, **kw):
        op = row.operator(f"{prefix}.{verb}_{kind}_profile", **kw)
        if group_index is not None:
            op.group_index = group_index

    if _profile_path_exists(getattr(owner, f"{kind}_profile_path")):
        row.prop(owner, f"{kind}_profile_selection", text="Profile")
        button("open", text="", icon="FILEBROWSER")
        button("clear", text="", icon="X")
        button("reload", text="", icon="FILE_REFRESH")
        button("save", text="", icon="FILE_TICK")
    else:
        button("open", text="Open Profile", icon="FILEBROWSER")
        button("save", text="", icon="FILE_TICK")


def _draw_velocity_keyframes(
    param_box, group, actual_index, show_angular=False, label="Velocity Overwrite"
):
    """Draw the per-object velocity keyframes UIList.

    ``show_angular`` adds the principal-axis spin controls (solid / shell /
    PDRD); rods omit them. ``label`` titles the box: PDRD passes a free-launch
    wording to distinguish this dynamic motion (set a velocity, then physics
    integrates) from the kinematic prescribed-path pins.
    """
    vel_box = param_box.box()
    row = vel_box.row()
    row.label(text=label, icon="FORCE_FORCE")
    assigned = get_assigned_by_selection_uuid(group, "velocity_object_selection")
    copy_sub = row.row(align=True)
    copy_sub.enabled = assigned is not None and len(assigned.velocity_keyframes) > 0
    op = copy_sub.operator("object.copy_velocity_keyframes", text="", icon="COPYDOWN")
    op.group_index = actual_index
    op = row.operator("object.paste_velocity_keyframes", text="", icon="PASTEDOWN")
    op.group_index = actual_index
    row.prop(group, "preview_velocity", text="", icon="HIDE_OFF" if group.preview_velocity else "HIDE_ON")
    row.prop(group, "velocity_object_selection", text="")

    if assigned is None:
        return

    row = vel_box.row()
    row.template_list(
        "OBJECT_UL_VelocityKeyframesList", "",
        assigned, "velocity_keyframes",
        assigned, "velocity_keyframes_index",
        rows=2,
    )
    col = row.column(align=True)
    add_op = col.operator("object.add_velocity_keyframe", icon="ADD", text="")
    add_op.group_index = actual_index
    rm_col = col.column(align=True)
    rm_col.enabled = can_remove(
        assigned.velocity_keyframes, assigned.velocity_keyframes_index)
    rm_op = rm_col.operator("object.remove_velocity_keyframe", icon="REMOVE", text="")
    rm_op.group_index = actual_index

    if assigned.velocity_keyframes and 0 <= assigned.velocity_keyframes_index < len(assigned.velocity_keyframes):
        kf = assigned.velocity_keyframes[assigned.velocity_keyframes_index]
        vel_box.prop(kf, "frame")
        # Translational overwrite, gated by its own checkbox. Direction /
        # Speed are HIDDEN (not merely greyed out) while disabled.
        lin_box = vel_box.box()
        lin_box.prop(kf, "enable_translational")
        if kf.enable_translational:
            lin_sub = lin_box.column()
            lin_sub.prop(kf, "direction")
            lin_sub.prop(kf, "speed")
        # Angular (spin) overwrite, gated by its own checkbox. Solid / shell /
        # PDRD only; the axis is one of the body's principal axes. Its
        # fields are likewise hidden while disabled.
        if show_angular:
            spin_box = vel_box.box()
            spin_box.prop(kf, "enable_angular")
            if kf.enable_angular:
                spin_sub = spin_box.column()
                spin_sub.prop(kf, "angular_axis")
                if kf.angular_axis == "CUSTOM":
                    spin_sub.prop(kf, "angular_axis_custom")
                spin_sub.prop(kf, "angular_speed")


def _draw_lock_translation(param_box, group, actual_index):
    """Draw the per-object Lock Translation / Lock Rotation UI.

    One box, one object picker, one eye toggle: the selected object's
    mass-weighted center of mass can be restricted to a fixed
    world-space line (Lock Translation) and, independently, its
    mass-weighted best-fit rigid rotation can be restricted about a
    fixed world-space axis (Lock Rotation), while deformation stays
    free in both cases. Lock Rotation itself has two axis modes, toggled
    by `lock_rotation_prohibit_axis`: unchecked (default) allows rotation
    about the axis only; checked forbids rotation about the axis and
    frees the perpendicular rotation plane instead. Either lock can also
    saturate: `lock_translation_all` pins the center of mass to a point
    and `lock_rotation_all` forbids rotation about every axis, and in
    both cases the axis below it stops meaning anything. The lock
    checkboxes are independent booleans on the same AssignedObject:
    either, both, or neither of Lock Translation / Lock Rotation may be
    enabled. Per object (like the PDRD Hinge box above), since one group
    can hold several bodies, each locked to its own axis or axes: an
    expandable box with a single object picker shared by both locks
    rather than one group-wide toggle. Available for every dynamic type
    (SOLID, SHELL, ROD, PDRD, SAND). The eye toggle previews every
    enabled lock, translation and rotation alike, for the whole group.

    Two idioms are mixed here on purpose. The enable checkbox HIDES the
    controls under it, the surrounding convention for a gated control.
    An all-axes checkbox instead DISABLES the axis controls it makes
    meaningless, and says in a label why: a control that vanishes the
    moment you tick a nearby box reads as a bug and sends the user
    hunting for the setting they just lost, while a grayed-out one with
    a reason beside it reads as the explanation it is, and shows the
    axis value that is still stored and comes back when the box is
    unticked.
    """
    lock_box = param_box.box()
    row = lock_box.row()
    row.label(text="Lock Translation", icon="LOCKED")
    row.prop(
        group,
        "preview_lock_translation",
        text="",
        emboss=False,
        icon="HIDE_OFF" if group.preview_lock_translation else "HIDE_ON",
    )
    row.prop(group, "lock_translation_object_selection", text="")
    assigned = get_assigned_by_selection_uuid(group, "lock_translation_object_selection")
    if assigned is None:
        return
    lock_box.prop(assigned, "lock_translation_enable")
    # The axis field is HIDDEN, not merely disabled, unless its own
    # checkbox is checked.
    if assigned.lock_translation_enable:
        lock_box.prop(assigned, "lock_translation_all")
        axis_col = lock_box.column()
        axis_col.enabled = not assigned.lock_translation_all
        axis_col.prop(assigned, "lock_translation_axis")
    note = status_notes.translation_lock_note(assigned)
    if note is not None:
        status_notes.draw_note(lock_box, note)
    lock_box.prop(assigned, "lock_rotation_enable")
    if assigned.lock_rotation_enable:
        lock_box.prop(assigned, "lock_rotation_all")
        rotation_col = lock_box.column()
        rotation_col.enabled = not assigned.lock_rotation_all
        rotation_col.prop(assigned, "lock_rotation_prohibit_axis")
        rotation_col.prop(assigned, "lock_rotation_axis")
    note = status_notes.rotation_lock_note(assigned)
    if note is not None:
        status_notes.draw_note(lock_box, note)


def _draw_intersection_allowance(box, group, spec, actual_index):
    """One allowance: the checkbox, and the objects it reaches.

    While "Apply to All Objects" is on, the allowance covers every object
    assigned to the group, which is what the checkbox alone has always
    meant. Off, it covers only the objects in the list, and the list plus
    its buttons are drawn grayed out rather than hidden while the switch is
    on, so the narrowing is visibly available instead of appearing only once
    somebody thinks to turn a switch off.

    The list itself is drawn only while the allowance is enabled: with the
    allowance off there is nothing for a subset to narrow, and the panel
    already draws the enable / disable of a feature's own sub-settings that
    way (strain limiting, inflation, plasticity, soft constraints).
    """
    from ...models.intersection_allowances import allowance_fixed_on

    if allowance_fixed_on(group, spec):
        # Drawn ticked and grayed out rather than hidden, so the panel says
        # the allowance is always in force instead of leaving it absent.
        row = box.row()
        row.enabled = False
        row.label(text=spec.label, icon="CHECKBOX_HLT")
        col = box.column(align=True)
        # [feature] hint:_draw_intersection_allowance.always_allowed_self_intersections_and
        draw_hint(
            col, bpy.context, iface_("Always allowed: self-intersections and"), icon="INFO", depth=2)
        # [feature] hint:_draw_intersection_allowance.intersections_with_other_static_objects
        draw_hint(
            col, bpy.context, iface_("intersections with other static objects"), icon="BLANK1", depth=2)
        return

    box.prop(group, spec.enable_prop)
    if not getattr(group, spec.enable_prop):
        return

    sub = box.box()
    sub.prop(group, spec.all_objects_prop)
    applies_to_all = getattr(group, spec.all_objects_prop)

    collection = getattr(group, spec.objects_prop)
    list_col = sub.column()
    list_col.enabled = not applies_to_all
    row = list_col.row()
    row.template_list(
        "OBJECT_UL_IntersectionAllowanceObjectsList", spec.key,
        group, spec.objects_prop,
        group, spec.index_prop,
        rows=2,
    )
    buttons = row.column(align=True)
    add_op = buttons.operator(
        "object.add_intersection_allowance_objects", icon="ADD", text="")
    add_op.group_index = actual_index
    add_op.allowance = spec.key
    remove = buttons.column(align=True)
    remove.enabled = 0 <= getattr(group, spec.index_prop) < len(collection)
    rm_op = remove.operator(
        "object.remove_intersection_allowance_object", icon="REMOVE", text="")
    rm_op.group_index = actual_index
    rm_op.allowance = spec.key
    clear = buttons.column(align=True)
    clear.enabled = len(collection) > 0
    clear_op = clear.operator(
        "object.clear_intersection_allowance_objects", icon="TRASH", text="")
    clear_op.group_index = actual_index
    clear_op.allowance = spec.key

    # What the group will actually ship, rather than what the list holds. An
    # entry naming an object the group no longer holds, or one excluded from
    # the simulation, reaches nothing, and the count is the only place that
    # difference is visible before a build.
    note = status_notes.allowance_note(group, spec)
    if note is not None:
        status_notes.draw_note(list_col, note)


def _draw_intersection_allowances(param_box, group, actual_index):
    """Allowances that let a run start, and keep going, through an overlap
    the scene arrives with (issue #138).

    Drawn for EVERY group type, after the type-specific material block: an
    intersection is a property of a pair of elements, not of a material
    model, and a garment is as likely to be fitted through a STATIC collider
    as through another garment.

    On a STATIC group the control reaches the solver only when the collider is
    part of the solved scene, which means animated, soft-constrained, or named
    as one end of a cross-stitch; each of those decodes to a pin shell whose
    vertices carry the policy. A collider that is none of them stays a
    contact-only collision mesh and no box on its group changes any pair. It
    is drawn anyway rather than hidden, per the panel rule that a conditional
    control stays visible; deciding which of the three conditions holds would
    mean inspecting the group's ops and stitches on every redraw.

    Allow Self-Intersections on a STATIC group is the exception: it is always
    in force (``allowance_fixed_on``), because no pair between two static
    elements is ever checked or contacted, so it is drawn ticked and grayed
    out with a note saying so.

    Every setting reaches every object the group holds until the user
    narrows it, and self versus inter-object is decided per OBJECT whichever
    way it is narrowed. Two objects of one group therefore make an
    inter-object pair, which neither the self nor the inter-group allowance
    covers. The second label states that in the one case where the
    difference decides the outcome: the group holds more than one object and
    enables one of those two without the inter-object allowance.
    """
    from ...models.intersection_allowances import (
        EXISTING_ALLOWANCE,
        INTERSECTION_ALLOWANCES,
        allowance_offered,
    )

    box = param_box.box()
    box.label(text="Allow Intersections")
    for spec in INTERSECTION_ALLOWANCES:
        if allowance_offered(group, spec):
            _draw_intersection_allowance(box, group, spec, actual_index)
    if any(getattr(group, spec.enable_prop)
           for spec in INTERSECTION_ALLOWANCES
           if spec is not EXISTING_ALLOWANCE):
        # [feature] hint:_draw_intersection_allowances.allowed_pairs_pass_through_with_no
        draw_hint(
            box, bpy.context, iface_("Allowed pairs pass through, with no contact"), icon="INFO", depth=2)
    if allowance_offered(group, EXISTING_ALLOWANCE) and getattr(
            group, EXISTING_ALLOWANCE.enable_prop):
        # [feature] hint:_draw_intersection_allowances.only_pairs_tangled_at_the_start
        draw_hint(
            box, bpy.context, iface_("Only pairs tangled at the start pass through"),
            icon="INFO", depth=2)
    # Allow Rest Proximity, offered wherever Allow Existing Intersections is
    # (every type but SAND) and reaching every object of the group: a
    # checkbox, and its distance only while it is checked.
    if allowance_offered(group, EXISTING_ALLOWANCE):
        box.prop(group, "allow_rest_proximity")
        if group.allow_rest_proximity:
            box.prop(group, "rest_proximity_distance")
            # [feature] hint:_draw_intersection_allowances.pairs_this_close_at_the_start
            draw_hint(
                box, bpy.context, iface_("Pairs this close at the start pass through"), icon="INFO", depth=2)
    # A SAND group is never offered either switch, and the build refuses one
    # that carries it on, so a switch left on (the group was switched to SAND
    # while it was on, or a paste or an older file brought it) is drawn, in
    # alert, for as long as it is on, so it can be turned off.
    from ...models.intersection_allowances import (
        SAND_UNOFFERED_SWITCHES,
        unoffered_switch_stuck_on,
    )

    for name in SAND_UNOFFERED_SWITCHES:
        if unoffered_switch_stuck_on(group, name):
            row = box.row()
            row.alert = True
            row.prop(group, name)
            # [feature] hint:_draw_intersection_allowances.not_supported_on_sand_turn_it
            box.label(text="Not supported on sand: turn it off", icon="ERROR")
    note = status_notes.inter_object_note(group)
    if note is not None:
        status_notes.draw_note(box, note)


def _draw_force_field_targets(layout, context, params, source, source_name):
    """Apply to All Groups, or the list of groups the source is narrowed to.

    A field object with no target entry reaches every group; its checkbox is
    then an operator that creates the entry, since a draw may not write.
    """
    from ...models import force_field_targets as targets

    apply_all, groups, owner, index_attr = targets.source_view(params, source)
    row = layout.row()
    if source == targets.SCRIPT:
        row.prop(params, "force_field_script_all")
        owner, groups, index_attr = params, params.force_field_script_groups, (
            "force_field_script_groups_index")
    elif groups is None:
        # Drawn like the checkbox it stands in for: left-aligned, no emboss.
        row.alignment = "LEFT"
        op = row.operator("scene.force_field_choose_groups",
                          text="Apply to All Groups", icon="CHECKBOX_HLT", emboss=False)
        op.source = source_name
        op.is_script = source == targets.SCRIPT
    else:
        row.prop(owner, "apply_all")
    if apply_all or groups is None:
        return
    list_row = layout.row()
    list_attr = "force_field_script_groups" if source == targets.SCRIPT else "groups"
    list_row.template_list("SCENE_UL_ForceFieldGroups", f"ff_{source_name}",
                           owner, list_attr, owner, index_attr, rows=2)
    col = list_row.column(align=True)
    op = col.operator_menu_enum("scene.force_field_add_group", "group", text="", icon="ADD")
    op.source = source_name
    op.is_script = source == targets.SCRIPT
    rm_col = col.column(align=True)
    rm_col.enabled = can_remove(groups, getattr(owner, index_attr))
    op = rm_col.operator("scene.force_field_remove_group", text="", icon="REMOVE")
    op.source = source_name
    op.is_script = source == targets.SCRIPT
    if len(groups) == 0:
        # [feature] hint:_draw_force_field_targets.choose_at_least_one_group
        layout.label(text="Choose at least one group", icon="ERROR")


def _draw_force_field_row(box, context, params, obj):
    """One field object: its name and Blender's name for its type, whether
    Transfer would send it and why not, a Fluid Flow's source, and the groups
    it pushes.

    The status is ``force_field_status``'s, the one MCP and the Python API
    report. A Fluid Flow's lines come from its source's metadata at the
    current frame, never from its grid, so a redraw stays cheap.
    """
    from ...core import force_field as ff
    from . import force_field_status as status

    scene = context.scene
    static = status.static_refusal(obj)
    fluid = status.fluid_info(obj, scene, params, context.view_layer.depsgraph)
    problem = static or status.scene_problem(scene, params, obj) or (
        fluid or {}).get("problem")
    field_box = box.box()
    kind = iface_(status.type_name(obj.field.type))
    field_box.label(text=f"{obj.name}: {kind}", translate=False,
                    icon="ERROR" if problem else "CHECKMARK")
    if problem:
        status.draw_wrapped(field_box, context, problem, depth=2)
    if fluid is not None:
        for text, icon in status.fluid_lines(fluid):
            status.draw_wrapped(field_box, context, text, icon=icon, depth=2)
    if static is None:
        _draw_force_field_targets(field_box, context, params, obj, obj.name)
        # Transfer refuses a field that reaches no simulated object; said
        # here first.
        if not ff.pushed_objects(scene, params, obj):
            status.draw_wrapped(
                field_box, context,
                iface_("Pushes no object: assign objects to the groups it reaches"),
                icon="ERROR", depth=2)


def _draw_fluid_sim_pick(layout, state, group):
    """The fluid simulator the group's objects push and are pushed by. A
    Sand group has none to pick; one that still names one says so."""
    from ...models.fluid_sims import INFLUENCED_TYPES

    note = status_notes.fluid_sim_note(group)
    if group.object_type in INFLUENCED_TYPES or note is not None:
        # The label has a row of its own: beside the picker it is cut short.
        column = layout.column(align=True)
        column.label(text="Influenced by Fluid Simulator", icon="OUTLINER_OB_FORCE_FIELD")
        column.prop_search(group, "fluid_sim", state, "fluid_sims", text="")
        if group.object_type == "ROD" and group.fluid_sim:
            column.prop(group, "strand_diameter")
    if note is not None:
        status_notes.draw_note(layout, note)


def _draw_linear_system_solver(layout, context, params):
    """The Linear System Solver box: the PCG limits and the preconditioner.

    The Schwarz level count is drawn only under Schwarz, which is the one
    preconditioner that reads it. Under Multigrid the box says when Transfer
    will refuse the scene, from the predicate the encoder asks, so the artist
    reads the refusal where the choice is made.
    """
    ls_box = layout.box()
    ls_row = ls_box.row()
    ls_row.prop(
        params,
        "show_linear_system_solver",
        icon="TRIA_DOWN" if params.show_linear_system_solver else "TRIA_RIGHT",
        emboss=False,
        icon_only=True,
    )
    ls_row.label(text="Linear System Solver", icon="SETTINGS")
    if not params.show_linear_system_solver:
        return
    ls_box.prop(params, "cg_max_iter")
    ls_box.prop(params, "cg_tol")
    ls_box.prop(params, "precond")
    if params.precond == "SCHWARZ":
        ls_box.prop(params, "schwarz_levels")
    note = status_notes.multigrid_note(context.scene, params)
    if note is not None:
        status_notes.draw_note(ls_box, note)


def _draw_force_fields(layout, context, params):
    """The scene's force fields: each field object with its status and the
    groups it pushes, the exact script, and the Visualize overlay.

    The Compile and Check button is drawn ALWAYS and disabled with a status
    line when it cannot run, from the same predicate the
    operator polls.
    """
    from ...core import force_field as ff
    from . import force_field_status as status
    from .force_field_ops import check_unavailable_reason
    from .overlay_geometry.force_field import preview_errors

    box = layout.box()
    row = box.row()
    row.prop(
        params,
        "show_force_field",
        icon="TRIA_DOWN" if params.show_force_field else "TRIA_RIGHT",
        emboss=False,
        icon_only=True,
    )
    row.label(text="Force Fields", icon="FORCE_TURBULENCE")
    if not params.show_force_field:
        return

    box.prop(params, "force_field_collection")
    objs = ff.field_objects(context.scene, params)
    if objs:
        for obj in objs:
            _draw_force_field_row(box, context, params, obj)
    else:
        # [feature] hint:_draw_force_fields.no_force_field_objects
        box.label(text="No force field objects", icon="INFO")

    script_box = box.box()
    script_box.label(text="Script")
    row = script_box.row(align=True)
    row.prop(params, "force_field_script", text="")
    row.operator("scene.force_field_new_script", text="", icon="ADD")
    script_box.operator("scene.force_field_builtins", icon="HELP")
    if params.force_field_script is not None:
        from ...models.force_field_targets import SCRIPT

        _draw_force_field_targets(script_box, context, params, SCRIPT, SCRIPT)
    reason = check_unavailable_reason(context)
    check_row = script_box.row()
    check_row.enabled = reason == ""
    check_row.operator("solver.force_field_check", icon="CHECKMARK")
    text = params.force_field_script
    if reason:
        script_box.label(text=reason, icon="INFO")
    elif text is not None:
        state = ff.check_state()
        result = ff.check_result_for(text.as_string())
        if state["running"]:
            script_box.label(text="Checking...", icon="TIME")
        elif result is None:
            # [feature] hint:_draw_force_fields.not_checked_since_the_last_edit
            script_box.label(text="Not checked since the last edit", icon="INFO")
        elif result.get("ok"):
            status.draw_wrapped(
                script_box, context,
                iface_("Force field script OK: {summary}").format(
                    summary=result.get("summary", "")),
                icon="CHECKMARK", depth=2)
        else:
            line = result.get("line")
            where = iface_("Line {line}: ").format(line=line) if line else ""
            status.draw_wrapped(script_box, context, f"{where}{result.get('error', '')}",
                                icon="ERROR", depth=2)

    viz_box = box.box()
    viz_box.prop(params, "force_field_visualize")
    if params.force_field_visualize:
        viz_box.row().prop(params, "force_field_preview_resolution")
        pw, ph, pd = params.force_field_preview_resolution
        draw_wrapped(
            viz_box, context, iface_("{count} arrows at the current frame, drawing only").format(
                count=pw * ph * pd), icon="INFO", depth=2)
        # A field the overlay could not read is left out of the drawing and
        # named here (each message names its field); the others still draw.
        for error in preview_errors():
            status.draw_wrapped(viz_box, context,
                                iface_("Not drawn: {error}").format(error=error),
                                icon="ERROR", depth=2)


def _material_prop(layout, group, prop_name, text=None):
    """One material parameter row: the value, a lock, and the animate knob.

    `text` overrides the field label, for the rows whose label depends on
    another setting (Young's modulus reads Pa or Pa/rho).

    Mirrors Transform > Location. The padlock guards the value against the
    tools that overwrite a whole group at once (material presets, paste
    material), and `prop_decorator` is Blender's OWN keyframe control, so a
    keyframe inserted here behaves exactly as it does anywhere else in Blender
    and shows the same animated / keyed colouring on the field.

    Only the value is disabled by the lock. The padlock and the decorator stay
    live, or a locked property could be neither unlocked nor keyed from the
    panel that locked it.
    """
    locked = is_locked(group, prop_name)
    row = layout.row(align=True)
    field = row.row(align=True)
    field.enabled = not locked
    if text is None:
        field.prop(group, prop_name)
    else:
        field.prop(group, prop_name, text=text)
    row.prop(
        group,
        lock_name(prop_name),
        text="",
        emboss=False,
        icon="LOCKED" if locked else "UNLOCKED",
    )
    row.prop_decorator(group, prop_name)


def _draw_warp_weft(layout, group, heading, warp_name, weft_name):
    """A warp and weft pair under one heading.

    The properties' own names, "... (Warp)" and "... (Weft)", are cut to the
    same text at the default sidebar width, so the fields say only which
    direction they are.
    """
    col = layout.column(align=True)
    col.label(text=heading, translate=False)
    _material_prop(col, group, warp_name, text=iface_("Warp"))
    _material_prop(col, group, weft_name, text=iface_("Weft"))


def _draw_material_maps(param_box, group, actual_index):
    """Draw the group's spatial material maps.

    Each row is one parameter varied across the surface, or along a rod,
    blended from this group's own slider toward the row's target and weighted
    per vertex. A row with no source name is drawn in alert color: an unnamed
    source cannot be resolved at encode and would abort the transfer, so it is
    worth showing before the artist presses it.

    A row's own source is the map at the start frame. Its samples name later
    sources, and the weights between two consecutive samples are their linear
    interpolation, so a constant hold is two samples naming one source.
    """
    box = param_box.box()
    box.label(text="Spatial Material Maps", icon="GROUP_VERTEX")
    row = box.row()
    row.template_list(
        "OBJECT_UL_MaterialMapsList",
        "",
        group,
        "material_maps",
        group,
        "material_maps_index",
        rows=2,
    )
    buttons = row.column(align=True)
    buttons.operator(
        "object.ppf_add_material_map", text="", icon="ADD"
    ).slot = actual_index
    rm_col = buttons.column(align=True)
    rm_col.enabled = can_remove(group.material_maps, group.material_maps_index)
    rm_col.operator(
        "object.ppf_remove_material_map", text="", icon="REMOVE"
    ).slot = actual_index
    if group.object_type == "SOLID":
        # [feature] hint:_draw_material_maps.interior_values_are_extended_from_the
        draw_hint(
            box, bpy.context, iface_("Interior values are extended from the painted surface"), icon="INFO", depth=2)
    if 0 <= group.material_maps_index < len(group.material_maps):
        selected = group.material_maps[group.material_maps_index]
        detail = box.column(align=True)
        detail.prop(selected, "source_type")
        detail.prop(selected, "source_name")
        detail.prop(selected, "target_value")
        box.separator()
        # [feature] hint:_draw_material_maps.the_source_above_is_the_map
        draw_hint(
            box, bpy.context, iface_("The source above is the map at the start frame"), depth=2)
        sample_row = box.row()
        sample_row.template_list(
            "OBJECT_UL_MaterialMapSamplesList",
            "",
            selected,
            "samples",
            selected,
            "samples_index",
            rows=2,
        )
        sample_buttons = sample_row.column(align=True)
        sample_buttons.operator(
            "object.ppf_add_material_map_sample", text="", icon="ADD"
        ).slot = actual_index
        rm_col = sample_buttons.column(align=True)
        rm_col.enabled = can_remove(selected.samples, selected.samples_index)
        rm_col.operator(
            "object.ppf_remove_material_map_sample", text="", icon="REMOVE"
        ).slot = actual_index
        if 0 <= selected.samples_index < len(selected.samples):
            sample = selected.samples[selected.samples_index]
            sample_detail = box.column(align=True)
            sample_detail.prop(sample, "frame")
            sample_detail.prop(sample, "source_type")
            sample_detail.prop(sample, "source_name")


def _draw_contact_distances(param_box, group):
    """A group's contact gap and offset, and the limit on the gap.

    A ROD authors absolute distances only, since the box around a strand says
    nothing about how thick it is. The local gap limit is drawn for the types
    in CONTACT_GAP_LIMIT_TYPES, every one with a mesh to measure. SAND draws
    its own box, a gap beside its grain radius.
    """
    contact_box = param_box.box()
    relative = False
    if group.object_type != "ROD":
        contact_box.prop(group, "use_group_bounding_box_diagonal")
        relative = group.use_group_bounding_box_diagonal
    if relative:
        _material_prop(contact_box, group, "contact_gap_rat")
        _material_prop(contact_box, group, "contact_offset_rat")
    else:
        _material_prop(contact_box, group, "contact_gap")
        _material_prop(contact_box, group, "contact_offset")
    if group.object_type in CONTACT_GAP_LIMIT_TYPES:
        contact_box.prop(group, "contact_gap_limit_percent")


def _draw_collision_windows(param_box, group, actual_index):
    """Draw the collision active duration windows UI."""
    cw_box = param_box.box()
    cw_box.prop(group, "use_collision_windows")
    if not group.use_collision_windows:
        return

    row = cw_box.row()
    row.label(text="Active Windows", icon="TIME")
    row.prop(group, "collision_window_object_selection", text="")

    assigned = get_assigned_by_selection_uuid(group, "collision_window_object_selection")
    if assigned is None:
        return

    row = cw_box.row()
    row.template_list(
        "OBJECT_UL_CollisionWindowsList", "",
        assigned, "collision_windows",
        assigned, "collision_windows_index",
        rows=2,
    )
    col = row.column(align=True)
    add_op = col.operator("object.add_collision_window", icon="ADD", text="")
    add_op.group_index = actual_index
    rm_col = col.column(align=True)
    rm_col.enabled = can_remove(
        assigned.collision_windows, assigned.collision_windows_index)
    rm_op = rm_col.operator("object.remove_collision_window", icon="REMOVE", text="")
    rm_op.group_index = actual_index

    if assigned.collision_windows and 0 <= assigned.collision_windows_index < len(assigned.collision_windows):
        entry = assigned.collision_windows[assigned.collision_windows_index]
        row = cw_box.row(align=True)
        row.prop(entry, "frame_start")
        row.prop(entry, "frame_end")

    # [feature] hint:_draw_collision_windows.invisible_colliders_always_active
    cw_box.label(text="Invisible colliders always active", icon="INFO")
    # [feature] hint:_draw_collision_windows.no_entries_contact_always_active
    cw_box.label(text="No entries = contact always active", icon="INFO")


def _draw_static_ops(pin_box, group, actual_index):
    """Draw the Transform UI for a STATIC group: the per-object
    move/spin/scale ops.

    The outer list (assigned_objects) is already shown in the group box
    above, so this draws the inner ops list plus per-op editor for
    whichever assigned object is active. Controls stay enabled even if
    the selected object has Blender fcurves; a warning label explains
    that fcurves will take precedence at simulate time.
    """
    idx = group.assigned_objects_index
    if idx < 0 or idx >= len(group.assigned_objects):
        # [feature] hint:_draw_static_ops.select_an_assigned_object_above
        pin_box.label(text="Select an assigned object above", icon="INFO")
        return
    assigned = group.assigned_objects[idx]

    from ...core.pc2 import has_static_deform_animation
    from ...core.uuid_registry import get_object_by_uuid
    from ...core.utils import has_transform_fcurves
    obj = get_object_by_uuid(assigned.uuid) if assigned.uuid else None

    if obj is None:
        pin_box.label(text="Object unresolved", icon="ERROR")
    elif has_static_deform_animation(obj):
        # [feature] hint:_draw_static_ops.object_has_a_deformation_cache_these
        draw_hint(
            pin_box, bpy.context, iface_("Object has a deformation cache — these ops will be ignored"), icon="ERROR", depth=2)
    elif has_transform_fcurves(obj):
        # [feature] hint:_draw_static_ops.object_has_blender_keyframes_these_ops
        draw_hint(
            pin_box, bpy.context, iface_("Object has Blender keyframes — these ops will be ignored"), icon="ERROR", depth=2)

    row = pin_box.row()
    row.template_list(
        "OBJECT_UL_StaticOpsList", "",
        assigned, "static_ops",
        assigned, "static_ops_index",
        rows=3,
    )
    btn_col = row.column(align=True)
    add_op = btn_col.operator_menu_enum(
        "object.add_static_op", "op_type", icon="ADD", text="",
    )
    add_op.group_index = actual_index
    ops, op_index = assigned.static_ops, assigned.static_ops_index
    sub = btn_col.column(align=True)
    sub.enabled = can_remove(ops, op_index)
    rm_op = sub.operator("object.remove_static_op", icon="REMOVE", text="")
    rm_op.group_index = actual_index
    sub = btn_col.column(align=True)
    sub.enabled = can_move(ops, op_index, -1)
    up_op = sub.operator("object.move_static_op", icon="TRIA_UP", text="")
    up_op.group_index = actual_index
    up_op.direction = -1
    sub = btn_col.column(align=True)
    sub.enabled = can_move(ops, op_index, 1)
    down_op = sub.operator("object.move_static_op", icon="TRIA_DOWN", text="")
    down_op.group_index = actual_index
    down_op.direction = 1

    # Per-op editor for the active row
    op_idx = assigned.static_ops_index
    if 0 <= op_idx < len(assigned.static_ops):
        op = assigned.static_ops[op_idx]
        editor = pin_box.box()
        row = editor.row(align=True)
        row.prop(op, "frame_start")
        row.prop(op, "frame_end")
        editor.prop(op, "transition")
        if op.op_type == "MOVE_BY":
            editor.prop(op, "delta")
        elif op.op_type == "SPIN":
            editor.prop(op, "spin_axis")
            editor.prop(op, "spin_angular_velocity")
            editor.label(text="Center: object origin", icon="OBJECT_ORIGIN")
        elif op.op_type == "SCALE":
            editor.prop(op, "scale_factor")
            editor.label(text="Center: object origin", icon="OBJECT_ORIGIN")


def _draw_pdrd_pins(pin_box, group, actual_index, context):
    """Specialized rigid-body (PDRD) pin UI: one Pins list.

    A PDRD body moves as one rigid transform, so a pin holds the picked
    vertices fixed (a corner = pivot, an edge = axis, 3+ = fully locked). That
    hold IS the static anchor; there is no separate anchor type. Optional
    motion steps (Translate / Rotate) drive the whole body along a prescribed
    path. A pin with no steps simply holds; adding a step makes it move. The
    cloth-only controls (Pull, Fix Weight Threshold, Capture Deformation,
    rest-pose tracking, pin profile, Scale, Torque) are intentionally
    absent here.
    """
    from ...core.uuid_registry import get_object_uuid

    col = pin_box.column()
    row = col.row()
    row.prop(group, "pin_vertex_group_items", text="")
    add = row.operator("object.add_pin_vertex_group", icon="ADD", text="Add")
    add.group_index = actual_index
    create = row.operator(
        "object.create_pin_vertex_group", icon="ADD", text="Create"
    )
    create.group_index = actual_index

    remove_enabled = (
        0 <= group.pin_vertex_groups_index < len(group.pin_vertex_groups)
    )
    row = col.row(align=True)
    sub = row.row(align=True)
    sub.enabled = remove_enabled
    rm = sub.operator("object.remove_pin_vertex_group", icon="REMOVE", text="Remove")
    rm.group_index = actual_index
    sub = row.row(align=True)
    sub.enabled = remove_enabled
    rn = sub.operator(
        "object.rename_pin_vertex_group", icon="SORTALPHA", text="Rename"
    )
    rn.group_index = actual_index

    col.template_list(
        "OBJECT_UL_PinVertexGroupsList", "",
        group, "pin_vertex_groups",
        group, "pin_vertex_groups_index",
    )
    row = col.row(align=True)
    row.prop(group, "pin_overlay_size", text="Size")
    sub = row.row(align=True)
    sub.enabled = can_move(
        group.pin_vertex_groups, group.pin_vertex_groups_index, -1)
    up = sub.operator("object.move_pin_vertex_group", icon="TRIA_UP", text="")
    up.group_index = actual_index
    up.direction = -1
    sub = row.row(align=True)
    sub.enabled = can_move(
        group.pin_vertex_groups, group.pin_vertex_groups_index, 1)
    dn = sub.operator("object.move_pin_vertex_group", icon="TRIA_DOWN", text="")
    dn.group_index = actual_index
    dn.direction = 1

    pin_idx = group.pin_vertex_groups_index
    if not (0 <= pin_idx < len(group.pin_vertex_groups)):
        return
    pin_item = group.pin_vertex_groups[pin_idx]

    # Edit-mode Select/Deselect while the pin's own object is open in Edit Mode.
    _pin_obj_uuid = pin_item.object_uuid or ""
    if (context_mode(context) in ("EDIT_MESH", "EDIT_CURVE")
            and context_edit_object(context) is not None
            and _pin_obj_uuid
            and get_object_uuid(context_edit_object(context)) == _pin_obj_uuid):
        srow = col.row(align=True)
        s = srow.operator("object.select_pin_vertices", icon="RESTRICT_SELECT_OFF")
        s.group_index = actual_index
        d = srow.operator("object.deselect_pin_vertices", icon="RESTRICT_SELECT_ON")
        d.group_index = actual_index

    # A pin holds fixed; an optional release frame drops it mid-sim.
    row = col.row(align=True)
    row.prop(pin_item, "use_pin_duration", text="Release")
    sub = row.row()
    sub.enabled = pin_item.use_pin_duration
    sub.prop(pin_item, "pin_duration", text="After (frames)")
    # [feature] hint:_draw_pdrd_pins.1_vertex_pivot_edge_2_axis
    draw_hint(
        col, context, iface_("1 vertex = pivot, edge (2) = axis, 3+ = fully locked"), icon="INFO", depth=2)

    # A rigid pin follows nothing. One that did before its group became rigid
    # is refused at Transfer, so the way to clear it stays here.
    from ...core.pin_follow import follows
    if follows(pin_item):
        col.prop(pin_item, "follow_surface", icon="MOD_SHRINKWRAP")

    # A PDRD group reaches this block instead of the shared pin block, so the
    # per-pin intersection allowance is drawn here as well. The encoder treats
    # a PDRD pin like any other (only STATIC is skipped), so a pin here carries
    # the flag to the solver the same way.
    row = col.row(align=True)
    row.prop(pin_item, "allow_intersection")
    if pin_item.allow_intersection:
        # [feature] hint:_draw_pdrd_pins.fully_pinned_faces_pass_through_partly
        draw_hint(
            col, context, iface_("Fully pinned faces pass through; "
                 "partly pinned ones still collide"), icon="INFO", depth=2)

    # Optional motion steps. No steps -> the pin just holds.
    col.separator()
    col.label(text="Motion steps (optional):")
    col.template_list(
        "OBJECT_UL_PinOperationsList", "",
        pin_item, "operations",
        pin_item, "operations_index",
        rows=2,
    )
    row = col.row(align=True)
    tr = row.operator("object.add_pin_operation", text="Translate", icon="ADD")
    tr.group_index = actual_index
    tr.op_type = "MOVE_BY"
    ro = row.operator("object.add_pin_operation", text="Rotate", icon="ADD")
    ro.group_index = actual_index
    ro.op_type = "SPIN"
    sub = row.row(align=True)
    sub.enabled = can_remove(pin_item.operations, pin_item.operations_index)
    rmop = sub.operator("object.remove_pin_operation", text="Remove", icon="REMOVE")
    rmop.group_index = actual_index
    sub = row.row(align=True)
    sub.enabled = can_move(pin_item.operations, pin_item.operations_index, -1)
    upop = sub.operator("object.move_pin_operation", text="", icon="TRIA_UP")
    upop.group_index = actual_index
    upop.direction = -1
    sub = row.row(align=True)
    sub.enabled = can_move(pin_item.operations, pin_item.operations_index, 1)
    dnop = sub.operator("object.move_pin_operation", text="", icon="TRIA_DOWN")
    dnop.group_index = actual_index
    dnop.direction = 1
    if not pin_item.operations:
        # [feature] hint:_draw_pdrd_pins.no_steps_the_pin_holds_fixed
        col.label(text="No steps: the pin holds fixed", icon="PINNED")

    op_idx = pin_item.operations_index
    if 0 <= op_idx < len(pin_item.operations):
        op = pin_item.operations[op_idx]
        op_box = col.box()
        if op.op_type == "MOVE_BY":
            op_box.label(text="Translate:")
            op_box.prop(op, "delta")
            frow = op_box.row(align=True)
            frow.prop(op, "frame_start")
            frow.prop(op, "frame_end")
            op_box.prop(op, "transition")
        elif op.op_type == "SPIN":
            op_box.label(text="Rotate:")
            # Curated center: Centroid or a picked vertex only. Drawn as two
            # single-value enum toggles so the cloth-oriented Absolute and
            # Max-Towards modes never appear for a rigid body.
            crow = op_box.row(align=True)
            crow.prop_enum(op, "spin_center_mode", "CENTROID")
            crow.prop_enum(op, "spin_center_mode", "VERTEX")
            if op.spin_center_mode == "VERTEX":
                vrow = op_box.row(align=True)
                vrow.prop(op, "spin_center_vertex")
                pick = vrow.operator(
                    "object.pick_vertex_center", icon="EYEDROPPER", text=""
                )
                pick.group_index = actual_index
                pick.target = "spin"
                op_box.prop(op, "show_vertex_spin")
            op_box.prop(op, "spin_axis")
            op_box.prop(op, "spin_angular_velocity")
            op_box.prop(op, "spin_flip")
            frow = op_box.row(align=True)
            frow.prop(op, "frame_start")
            frow.prop(op, "frame_end")
            op_box.prop(op, "transition")
        else:
            # A non-curated op (e.g. a Scale/Torque step imported from a scene
            # built in the generic panel). Surface it rather than silently
            # hiding motion the body actually carries.
            op_box.label(
                text=iface_("{op_type}: edit in the generic panel").format(op_type=op.op_type),
                icon="INFO",
            )


_FTETWILD_FIELDS = (
    "edge_length_fac",
    "epsilon",
    "stop_energy",
    "num_opt_iter",
    "optimize",
    "simplify",
    "coarsen",
)
_TETGEN_FIELDS = (
    "min_ratio",
    "max_volume",
)


def _draw_tetrahedralizer(param_box, group, actual_index):
    """Draw the per-object tetrahedralizer picker and its overrides.

    SOLID groups only. Mirrors the Velocity Overwrite surface: an object
    dropdown selects which assigned mesh to edit, then a backend popup
    (fTetWild / TetGen) followed by that backend's per-field overrides,
    which live on the AssignedObject. With no override flag set, the
    backend's own default applies.
    """
    tet_box = param_box.box()
    row = tet_box.row()
    row.label(text="Tetrahedralizer", icon="MESH_ICOSPHERE")
    row.prop(group, "tet_object_selection", text="")

    assigned = get_assigned_by_selection_uuid(group, "tet_object_selection")
    if assigned is None:
        return

    tet_box.prop(assigned, "tet_backend", text="")
    if assigned.tet_backend == "TETGEN":
        for field in _TETGEN_FIELDS:
            sub_row = tet_box.row(align=True)
            sub_row.prop(assigned, f"tetgen_override_{field}", text="")
            sub = sub_row.row(align=True)
            sub.enabled = getattr(assigned, f"tetgen_override_{field}")
            sub.prop(assigned, f"tetgen_{field}")
    else:
        for field in _FTETWILD_FIELDS:
            sub_row = tet_box.row(align=True)
            sub_row.prop(assigned, f"ftetwild_override_{field}", text="")
            sub = sub_row.row(align=True)
            sub.enabled = getattr(assigned, f"ftetwild_override_{field}")
            sub.prop(assigned, f"ftetwild_{field}")


# Per-mesh cache: mesh.session_uid -> (counts, has_loose_edge), where counts
# is (n_verts, n_edges, n_polys, n_loops). Runs inside
# DYNAMICS_PT_Groups.draw(), and redraws fire on every mouse move.
#
# Equal counts do not mean equal topology: filling a hole and deleting a face
# elsewhere in one Edit Mode session leaves all four counts as they were while
# turning the deleted face's border edges loose. So an entry is also dropped
# whenever the depsgraph reports a geometry update of its mesh
# (``_drop_stitch_cache_on_geometry_update``), which every topology edit
# raises. The session id, unlike the address, is never handed to another mesh
# after this one is freed.
_stitch_cache: dict[int, tuple[tuple[int, int, int, int], bool]] = {}


@bpy.app.handlers.persistent
def _drop_stitch_cache_on_geometry_update(scene, depsgraph):
    if not _stitch_cache:
        return
    for update in depsgraph.updates:
        if update.is_updated_geometry and isinstance(update.id, bpy.types.Mesh):
            _stitch_cache.pop(update.id.original.session_uid, None)


def _mesh_has_loose_edge(mesh) -> bool:
    """Return True if `mesh` has any edge not referenced by a polygon loop.

    Result is cached per-mesh and invalidated whenever vertex/edge/poly/loop
    counts change or the mesh's geometry is updated.
    """
    import numpy as np

    from ...core.numpy_mesh_utils import loop_edge_indices

    n_verts = len(mesh.vertices)
    n_edges = len(mesh.edges)
    n_polys = len(mesh.polygons)
    n_loops = len(mesh.loops)
    key = (n_verts, n_edges, n_polys, n_loops)
    uid = mesh.session_uid
    cached = _stitch_cache.get(uid)
    if cached is not None and cached[0] == key:
        return cached[1]

    if n_edges == 0:
        has = False
    elif n_loops == 0:
        has = True
    else:
        hits = np.zeros(n_edges, dtype=np.uint8)
        hits[loop_edge_indices(mesh)] = 1
        has = bool(int(hits.sum()) < n_edges)

    _stitch_cache[uid] = (key, has)
    return has


def group_has_stitch(group) -> bool:
    """Check if any assigned object in the group has stitch (loose) edges."""
    resolve = assigned_resolver()
    for obj_ref in group.assigned_objects:
        if not obj_ref.included:
            continue
        obj = resolve(obj_ref)
        if not obj or obj.type != "MESH":
            continue
        if _mesh_has_loose_edge(obj.data):
            return True
    return False


def _draw_stitch_stiffness(layout, group):
    """Draw the per-group stitch stiffness for SOLID and SHELL groups, and
    the switch that welds a SHELL group's stitches instead.

    A ROD group has none to draw: its edges are the rod, not stitches.

    The control is always drawn so it stays discoverable; it is disabled
    with a status label when the group has no loose-edge (intra-object)
    stitches, rather than hidden. The value drives this group's objects'
    stitch forces (resolved per stitch in the solver).
    """
    has = group_has_stitch(group)
    col = layout.column()
    col.enabled = has
    welds = False
    if group.object_type == "SHELL":
        col.prop(group, "stitch_weld")
        welds = group.stitch_weld
    row = col.column()
    row.enabled = not welds
    _material_prop(row, group, "stitch_stiffness")
    if not has:
        # [feature] hint:_draw_stitch_stiffness.no_loose_edge_stitches_in_this
        draw_hint(
            layout, bpy.context, iface_("No loose-edge stitches in this group"), icon="INFO", depth=2)


def _draw_shell_bend_rest(layout, group, actual_index):
    """The Shell group's rest-angle box: the Rest Angle dropdown, the
    per-object reference controls (From Reference Geometry) and Bend
    Plasticity, which starts from whichever Rest Angle is chosen."""
    layout.prop(group, "bend_rest_angle_source")
    if group.bend_rest_angle_source == "FROM_REFERENCE":
        _draw_bend_reference(layout, group, actual_index)
    _draw_bend_plasticity(layout, group)


def _draw_bend_plasticity(layout, group):
    """Draw Keeps Folds (Shell) or the Bend Plasticity toggle, each with its sliders, then Bend Friction (Shell)."""
    if group.object_type == "SHELL":
        layout.prop(group, "keep_folds")
        if group.keep_folds:
            _material_prop(layout, group, "fold_radius")
            _material_prop(layout, group, "fold_share")
    if not keeps_folds(group):
        layout.prop(group, "enable_bend_plasticity")
        if group.enable_bend_plasticity:
            _material_prop(layout, group, "bend_plasticity")
            _material_prop(layout, group, "bend_plasticity_threshold")
    if keeps_folds(group) or group.enable_bend_plasticity:
        _material_prop(layout, group, "bend_recovery")
        _material_prop(layout, group, "bend_creep_max_speed")
    if group.object_type == "SHELL":
        _material_prop(layout, group, "bend_friction")
        row = layout.column()
        row.enabled = group.bend_friction > 0.0 or bool(group.material_maps)
        _material_prop(row, group, "bend_friction_range")


def _draw_bend_reference(layout, group, actual_index):
    """Draw the per-object bending reference controls.

    Shown when the group's Rest Angle is From Reference Geometry. Lays out a
    pulldown of the group's objects; the selected object gets a Reference
    Source picker. A Reference Object source draws an eyedropper to pick (and
    an X to clear) the reference object; a Shape Key source draws a search
    field over the object's own shape keys; a Shape Key Mix source draws the
    mix's status. Every object in such a group reads its reference, so an
    object with none set gets an ERROR line naming what the Transfer will
    refuse.
    """
    from ...core.uuid_registry import get_object_by_uuid

    ref_box = layout.box()
    ref_box.label(text="Reference (per object):")
    ref_box.prop(group, "bend_ref_object_selection", text="")
    assigned = get_assigned_by_selection_uuid(group, "bend_ref_object_selection")
    if assigned is None:
        # [feature] hint:_draw_bend_reference.no_objects_in_this_group
        ref_box.label(text="No objects in this group", icon="INFO")
        return

    ref_box.prop(assigned, "bend_ref_source", text="Source")

    if assigned.bend_ref_source == "SHAPE_KEY":
        _draw_bend_reference_shape_key(ref_box, assigned)
    elif assigned.bend_ref_source == "SHAPE_KEY_MIX":
        _draw_bend_reference_shape_key_mix(ref_box, group, assigned)
    else:
        pick_row = ref_box.row(align=True)
        note = status_notes.bend_object_note(assigned)
        if note is not None:
            status_notes.draw_note(pick_row, note)
        else:
            pick_row.label(
                text=get_object_by_uuid(assigned.bend_ref_uuid).name,
                icon="MESH_DATA",
            )
        op = pick_row.operator("object.pick_bend_reference", text="", icon="EYEDROPPER")
        op.group_index = actual_index
        op.object_uuid = assigned.uuid
        clr = pick_row.operator("object.clear_bend_reference", text="", icon="X")
        clr.group_index = actual_index
        clr.object_uuid = assigned.uuid


def _draw_rest_shape(layout, group):
    """Draw the per-object elastic rest shape: a pulldown of the group's
    objects and the selected object's Rest Shape source, with the status of a
    shape-key mix and the refusals the Transfer applies to it.

    Read from declarations only (``shape_key_mix_animated``), never by
    stepping the timeline, since this runs in ``draw``.
    """
    layout.label(text="Rest Shape (per object):")
    layout.prop(group, "rest_shape_object_selection", text="")
    assigned = get_assigned_by_selection_uuid(group, "rest_shape_object_selection")
    if assigned is None:
        # [feature] hint:_draw_rest_shape.no_objects_in_this_group
        layout.label(text="No objects in this group", icon="INFO")
        return
    layout.prop(assigned, "rest_shape_source", text="Source")
    if assigned.rest_shape_source == "UV_PATTERN":
        from ...core.uuid_registry import get_object_by_uuid

        obj = get_object_by_uuid(assigned.uuid) if assigned.uuid else None
        if obj is not None and obj.type == "MESH":
            layout.prop_search(
                assigned, "pattern_uv_map", obj.data, "uv_layers", icon="GROUP_UVS",
            )
        else:
            layout.prop(assigned, "pattern_uv_map", icon="GROUP_UVS")
        layout.prop(assigned, "pattern_scale")
    if group.object_type == "SHELL":
        layout.prop(assigned, "grain_angle")
        grain = status_notes.grain_note(assigned)
        if grain is not None:
            status_notes.draw_note(layout, grain)
    note = status_notes.rest_shape_note(group, assigned)
    if note is not None:
        status_notes.draw_note(layout, note)


def _draw_bend_reference_shape_key_mix(layout, group, assigned):
    """Draw the status of a shape-key-mix reference and return whether the
    mix can be read.

    Nothing to pick: the mix is the object's own. The status line says
    whether the mix is animated (the rest angle then follows it) or static,
    and names the refusal the encoder applies to an animated mix in a Rod
    group before the artist meets it at Transfer.
    Read from declarations only (``shape_key_mix_animated``), never by
    stepping the timeline, since this runs in ``draw``.
    """
    readable, note = status_notes.bend_mix_note(group, assigned)
    status_notes.draw_note(layout, note)
    return readable


def _draw_bend_reference_shape_key(layout, assigned):
    """Draw the shape-key row of the bending reference controls and return
    whether the stored shape key resolves on the object.

    The search field is always drawn, disabled while the object has no shape
    keys; a status line says which precondition is missing, and an ERROR line
    names an unset key or a stored key that no longer exists (renamed or
    removed), both of which the encoder refuses.
    """
    from ...core.uuid_registry import get_object_by_uuid

    obj = get_object_by_uuid(assigned.uuid) if assigned.uuid else None
    keys = obj.data.shape_keys if obj is not None and obj.type == "MESH" else None

    row = layout.row(align=True)
    row.enabled = keys is not None
    if keys is not None:
        row.prop_search(
            assigned, "bend_ref_shape_key", keys, "key_blocks",
            text="", icon="SHAPEKEY_DATA",
        )
    else:
        row.prop(assigned, "bend_ref_shape_key", text="", icon="SHAPEKEY_DATA")

    note = status_notes.bend_shape_key_note(assigned)
    if note is not None:
        status_notes.draw_note(layout, note)
        return False
    return True


def _draw_damping(layout, group, include_bending):
    """Draw the per-group Rayleigh damping coefficients.

    Stiffness-proportional damping reuses each element's tangent stiffness:
    deformation_damping damps stretch/membrane/solid motion, bending_damping
    (shells and rods only) damps bending. 0 disables a term.
    """
    box = layout.box()
    box.label(text="Rayleigh Damping")
    _material_prop(box, group, "deformation_damping")
    if include_bending:
        _material_prop(box, group, "bending_damping")


def get_active_groups_with_indices(scene):
    """Get active groups with their actual property indices (for object_group_N)."""
    from ..state import N_MAX_GROUPS

    addon_data = get_addon_data(scene)
    for i in range(N_MAX_GROUPS):
        prop_name = f"object_group_{i}"
        group = getattr(addon_data, prop_name, None)
        if group and group.active:
            yield i, group


def draw_air(layout, state):
    """Real Air, its values folded away, or Air Drag and its friction."""
    box = layout.box()
    row = box.row()
    row.prop(state, "real_air")
    if state.real_air:
        row.prop(state, "show_real_air", text="", emboss=False,
                 icon="TRIA_DOWN" if state.show_real_air else "TRIA_RIGHT")
        if not state.show_real_air:
            return
        box.prop(state, "real_air_density")
        box.prop(state, "real_air_drag")
        box.prop(state, "real_air_low_speed")
        box.prop(state, "real_air_friction")
    else:
        box.prop(state, "air_density")
        box.prop(state, "air_friction")


# [feature] panel:SSH_PT_ObjectGroupsManager
class MAIN_PT_SceneConfiguration(Panel):
    bl_label = "Scene Configuration"
    bl_idname = "SSH_PT_ObjectGroupsManager"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = get_category_name()

    @classmethod
    def poll(cls, context):
        return has_addon_data(context.scene)

    @with_object_index
    def draw(self, context):
        layout = self.layout
        from ...nodes.editor import draw_graph_notice

        draw_graph_notice(layout, context)

        params = get_addon_data(context.scene).state

        # Scene param profile
        profile_row = layout.row(align=True)
        _draw_profile_row(profile_row, params, "scene", "scene")
        draw_refusal(layout, params, "scene_profile_selection")

        # Always name the rate the solver will actually run at. The FPS field
        # keeps its last value while the scene override is on, so showing the
        # field alone would quote a rate that is not in use.
        fps_box = layout.box()
        fps_box.prop(params, "use_scene_fps")
        if params.use_scene_fps:
            row = fps_box.row()
            row.label(text="FPS (from Scene):")
            row.label(text=str(context.scene.render.fps))
        else:
            fps_box.prop(params, "frame_rate")
        # Time Scale re-interprets how much simulated time one frame covers
        # (0.5 = the animation plays at half speed in solver seconds). Shown
        # in the same box as the rate so the two time knobs read together;
        # flag the slow-motion state whenever it is not real time.
        fps_box.prop(params, "time_scale")
        if params.time_scale != 1.0:
            row = fps_box.row()
            row.label(
                text=iface_("Animation at {percent}% speed").format(
                    percent=round(params.time_scale * 100)
                ),
                icon="TIME",
            )
        note = status_notes.scene_playback_note(context.scene, params)
        if note is not None:
            status_notes.draw_playback_note(fps_box, params, note)
        # Same reasoning as the FPS box: the Starting Frame field keeps its
        # last value while the scene override is on, so name the frame the
        # solve will actually start on rather than the field alone.
        start_box = layout.box()
        start_box.prop(params, "use_scene_frame_start")
        if params.use_scene_frame_start:
            row = start_box.row()
            row.label(text="Starting Frame (from Scene):")
            row.label(text=str(context.scene.frame_start))
        else:
            start_box.prop(params, "frame_start")
        layout.prop(params, "frame_count")
        layout.prop(params, "step_size")
        layout.prop(params, "min_newton_steps")
        draw_air(layout, params)
        # Same shape as the FPS box: name the factor the solve uses
        # (`encoder.resolve_world_scaling`); the field keeps its last value
        # while the scene's Unit Scale is taken.
        scale_box = layout.box()
        scale_box.prop(params, "use_scene_unit_scale")
        if params.use_scene_unit_scale:
            # Unit Scale is the one factor between a scene unit and a meter;
            # Blender's Length unit only picks how lengths are displayed, so it
            # is not part of the factor. Naming the length one unit stands for
            # makes that visible: Unit Scale 1000 reads "1 unit = 1 km".
            units = context.scene.unit_settings
            scale = units.scale_length
            system = units.system if units.system != "NONE" else "METRIC"
            one_unit = bpy.utils.units.to_string(
                system, "LENGTH", scale, precision=4, split_unit=False)
            row = scale_box.row()
            row.label(text="World Scaling (from Scene):")
            row.label(text=iface_("{scale:.4g} (1 unit = {one_unit})").format(
                scale=scale, one_unit=one_unit))
        else:
            scale_box.prop(params, "world_scaling")
        # Same shape as the FPS box: under Take Gravity from Scene, show the
        # vector the solve actually uses (`encoder.resolve_gravity_3d`), read
        # only, in place of the field, which keeps its value meanwhile.
        gravity_box = layout.box()
        gravity_box.prop(params, "use_scene_gravity")
        if params.use_scene_gravity:
            col = gravity_box.column()
            col.enabled = False
            col.prop(params, "scene_gravity_display")
            note = status_notes.scene_gravity_off_note(context.scene, params)
            if note is not None:
                status_notes.draw_note(gravity_box, note)
        else:
            gravity_box.prop(params, "gravity_3d")
        layout.prop(params, "preview_gravity_direction")

        has_shell_type = any(
            group.object_type == "SHELL"
            for group in iterate_active_object_groups(context.scene)
        )
        row = layout.row()
        row.enabled = has_shell_type
        row.prop(params, "inactive_momentum_frames")

        # Save and Checkpoints: collects Save State on Finish, the Auto
        # Save interval/retention, and the per-frame Save Checkpoints list.
        save_box = layout.box()
        row = save_box.row()
        row.prop(
            params,
            "show_save_and_checkpoints",
            icon="TRIA_DOWN" if params.show_save_and_checkpoints else "TRIA_RIGHT",
            emboss=False,
            icon_only=True,
        )
        row.label(text="Save and Checkpoints", icon="FILE_TICK")
        if params.show_save_and_checkpoints:
            save_box.prop(params, "save_state_on_finish")

            # Auto Save sub-box: the header checkbox enables periodic
            # auto-saving; the interval and retention fields stay visible
            # but disabled when it is off so the controls are discoverable.
            auto_box = save_box.box()
            row = auto_box.row()
            row.prop(
                params,
                "show_auto_save",
                icon="TRIA_DOWN" if params.show_auto_save else "TRIA_RIGHT",
                emboss=False,
                icon_only=True,
            )
            row.prop(params, "auto_save")
            if params.show_auto_save:
                col = auto_box.column()
                col.enabled = params.auto_save
                col.prop(params, "auto_save_interval")
                col.prop(params, "keep_states")

            # Save Checkpoints sub-box: an explicit list of frames at which
            # the solver writes a resumable state, independent of the
            # auto-save cadence.
            cp_box = save_box.box()
            row = cp_box.row()
            row.prop(
                params,
                "show_checkpoints",
                icon="TRIA_DOWN" if params.show_checkpoints else "TRIA_RIGHT",
                emboss=False,
                icon_only=True,
            )
            row.label(text="Save Checkpoints", icon="KEYFRAME")
            if params.show_checkpoints:
                cp_box.template_list(
                    "SCENE_UL_SaveCheckpointFrames", "",
                    params, "save_checkpoint_frames",
                    params, "save_checkpoint_frames_index",
                    rows=3,
                )
                btn_row = cp_box.row(align=True)
                btn_row.operator(
                    "scene.add_save_checkpoint",
                    text=iface_("Add Frame {frame}").format(frame=context.scene.frame_current),
                    icon="ADD",
                )
                rm_row = btn_row.row()
                rm_row.enabled = (
                    0 <= params.save_checkpoint_frames_index
                    < len(params.save_checkpoint_frames)
                )
                rm_row.operator("scene.remove_save_checkpoint", text="Remove", icon="REMOVE")

        wind_box = layout.box()
        row = wind_box.row()
        row.prop(
            params,
            "show_wind",
            icon="TRIA_DOWN" if params.show_wind else "TRIA_RIGHT",
            emboss=False,
            icon_only=True,
        )
        row.label(text="Wind", icon="FORCE_WIND")
        if params.show_wind:
            wind_box.prop(params, "wind_direction")
            wind_box.prop(params, "preview_wind_direction")
            wind_box.prop(params, "wind_strength")

        _draw_force_fields(layout, context, params)

        # The addon's own scene-parameter keyframe list is gone. Those settings
        # are keyframed on their own sliders now, the same gesture that drives
        # a material parameter, so the curves live on the timeline with every
        # other keyframe instead of in a list only this panel could show. A
        # saved scene's legacy entries are converted on load
        # (core/compat/scene_dyn_params.py); the PropertyGroups stay registered so
        # that conversion has something to read.
        # Invisible Colliders (enclosed box)
        ic_box = layout.box()
        ic_row = ic_box.row()
        ic_row.prop(
            params,
            "show_invisible_colliders",
            icon="TRIA_DOWN" if params.show_invisible_colliders else "TRIA_RIGHT",
            emboss=False,
            icon_only=True,
        )
        ic_row.label(text="Invisible Colliders", icon="GHOST_ENABLED")
        if params.show_invisible_colliders:
            ic_box.template_list(
                "SCENE_UL_InvisibleCollidersList", "",
                params, "invisible_colliders",
                params, "invisible_colliders_index",
                rows=2,
            )
            row = ic_box.row(align=True)
            row.operator_menu_enum(
                "scene.add_invisible_collider", "collider_type",
                text="Add", icon="ADD",
            )
            rm_row = row.row()
            rm_row.enabled = 0 <= params.invisible_colliders_index < len(params.invisible_colliders)
            rm_row.operator("scene.remove_invisible_collider", text="Remove", icon="REMOVE")

            ic_idx = params.invisible_colliders_index
            if 0 <= ic_idx < len(params.invisible_colliders):
                ic_item = params.invisible_colliders[ic_idx]
                prop_box = ic_box.box()
                prop_box.prop(ic_item, "name", text="Name")
                if ic_item.collider_type == "WALL":
                    prop_box.prop(ic_item, "position")
                    prop_box.prop(ic_item, "normal")
                else:
                    prop_box.prop(ic_item, "position")
                    prop_box.prop(ic_item, "radius")
                    row = prop_box.row()
                    row.prop(ic_item, "invert")
                    row.prop(ic_item, "hemisphere")
                prop_box.prop(ic_item, "contact_gap")
                prop_box.prop(ic_item, "friction")
                prop_box.prop(ic_item, "thickness")
                prop_box.prop(ic_item, "enable_active_duration")
                if ic_item.enable_active_duration:
                    prop_box.prop(ic_item, "active_duration")

                ic_box.separator()
                ic_box.template_list(
                    "SCENE_UL_ColliderKeyframesList", "",
                    ic_item, "keyframes",
                    ic_item, "keyframes_index",
                    rows=2,
                )
                kf_row = ic_box.row(align=True)
                kf_row.operator("scene.add_collider_keyframe", text="Add Keyframe", icon="ADD")
                kf_rm = kf_row.row()
                kf_rm.enabled = (
                    0 <= ic_item.keyframes_index < len(ic_item.keyframes)
                    and ic_item.keyframes_index > 0
                )
                kf_rm.operator("scene.remove_collider_keyframe", text="Remove", icon="REMOVE")

                kf_idx = ic_item.keyframes_index
                if 0 <= kf_idx < len(ic_item.keyframes):
                    kf = ic_item.keyframes[kf_idx]
                    kf_box = ic_box.box()
                    if kf_idx == 0:
                        # [feature] hint:MAIN_PT_SceneConfiguration.uses_base_properties_above
                        kf_box.label(text="Uses base properties above", icon="INFO")
                    else:
                        kf_box.prop(kf, "frame")
                        kf_box.prop(kf, "use_hold")
                        if not kf.use_hold:
                            kf_box.prop(kf, "position")
                            if ic_item.collider_type == "SPHERE":
                                kf_box.prop(kf, "radius")

        _draw_linear_system_solver(layout, context, params)

        advanced_box = layout.box()
        row = advanced_box.row()
        row.prop(
            params,
            "show_advanced_parameters",
            icon="TRIA_DOWN" if params.show_advanced_parameters else "TRIA_RIGHT",
            emboss=False,
            icon_only=True,
        )
        row.label(text="Advanced Params", icon="PREFERENCES")
        if params.show_advanced_parameters:
            advanced_box.prop(params, "vertex_air_damp")
            advanced_box.prop(params, "line_search_max_t")
            advanced_box.prop(params, "constraint_ghat")
            advanced_box.prop(params, "include_face_mass")
            advanced_box.prop(params, "repeatable")
            advanced_box.prop(params, "friction_mode")
            advanced_box.prop(params, "disable_contact")


# [feature] panel:DYNAMICS_PT_Groups
class DYNAMICS_PT_Groups(Panel):
    bl_label = "Dynamics Groups"
    bl_idname = "DYNAMICS_PT_Groups"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = get_category_name()

    @with_object_index
    def draw(self, context):
        layout = self.layout
        from ...nodes.editor import draw_graph_notice

        draw_graph_notice(layout, context)

        row = layout.row()
        row.operator("object.create_group", icon="PLUS")
        row.operator("object.delete_all_groups", icon="TRASH")

        for display_index, (actual_index, group) in enumerate(
            get_active_groups_with_indices(context.scene)
        ):
            box = layout.box()
            # Group header with collapse toggle
            row = box.row()
            # Use custom name if provided, otherwise default to "Group N"
            group_label = (
                group.name if group.name.strip()
                else iface_("Group {index}").format(index=display_index + 1)
            )
            group_icon = GROUP_TYPE_ICONS.get(group.object_type, {}).get(
                "header", "OBJECT_DATA"
            )
            row.prop(
                group,
                "show_group",
                icon="TRIA_DOWN" if group.show_group else "TRIA_RIGHT",
                emboss=False,
                icon_only=True,
            )
            row.label(text=group_label, icon=group_icon)
            op = row.operator("object.duplicate_group", text="", icon="DUPLICATE")
            op.group_index = actual_index
            draw_removed_pins(box, context, group.uuid)

            if group.show_group:
                # Group name field and type selection on same row
                row = box.row(align=True)
                row.prop(group, "name", text="Name")
                row.prop(group, "object_type", text="")

                row = box.row(align=True)
                row.prop(group, "show_overlay_color")
                if group.show_overlay_color:
                    row.prop(group, "color", text="")
                box.template_list(
                    "OBJECT_UL_AssignedObjectsList",
                    "",
                    group,
                    "assigned_objects",
                    group,
                    "assigned_objects_index",
                )
                # First row: Add Selected + Remove Object
                row = box.row()
                add_op = row.operator(
                    "object.add_objects_to_group",
                    icon="ADD",
                )
                add_op.group_index = actual_index
                col = row.column()
                col.enabled = (
                    0 <= group.assigned_objects_index < len(group.assigned_objects)
                )
                remove_op = col.operator(
                    "object.remove_object_from_group", icon="REMOVE"
                )
                remove_op.group_index = actual_index

                # Second row: Bake Animation + Bake Single Frame
                row = box.row()
                has_selection = 0 <= group.assigned_objects_index < len(group.assigned_objects)
                has_anim = False
                if has_selection:
                    from ...core.uuid_registry import resolve_assigned as _resolve
                    from ...core.pc2 import has_mesh_cache
                    _sel_obj = _resolve(group.assigned_objects[group.assigned_objects_index])
                    has_anim = _sel_obj is not None and has_mesh_cache(_sel_obj)
                # The bake operators' polls grey these while a bake or a
                # capture runs.
                col = row.column()
                col.enabled = has_anim
                bake_op = col.operator("object.bake_animation", icon="ACTION")
                bake_op.group_index = actual_index
                col = row.column()
                col.enabled = has_anim
                bake_frame_op = col.operator("object.bake_single_frame", icon="KEYFRAME")
                bake_frame_op.group_index = actual_index

                # Capture Deformation row: only meaningful for STATIC
                # groups whose selected assigned object deforms via
                # modifiers (Armature, MeshDeform, Lattice, shape keys,
                # geometry nodes, drivers). Always renders for STATIC so
                # the user can see the controls exist; per-button
                # ``enabled`` flags grey them out when the preconditions
                # aren't met (no selection, not deforming, no cache), and
                # each operator's poll does while a job is in flight.
                if group.object_type == "STATIC":
                    from .static_deform_ops import (
                        object_deformation_frame_count as _df_count,
                        object_has_deformation_cache as _has_df,
                        object_needs_deformation_capture as _needs_df,
                        static_capture_hint as _static_capture_hint,
                    )
                    from ...core.uuid_registry import resolve_assigned as _resolve_sd
                    _sd_obj = (
                        _resolve_sd(group.assigned_objects[group.assigned_objects_index])
                        if has_selection
                        else None
                    )
                    _deforms = (
                        _sd_obj is not None
                        and _needs_df(_sd_obj, context)
                    )
                    _has_cache = _sd_obj is not None and _has_df(_sd_obj)
                    row = box.row()
                    col = row.column()
                    col.enabled = _deforms
                    cap_op = col.operator(
                        "object.capture_static_deformation",
                        icon="REC",
                    )
                    cap_op.group_index = actual_index
                    col = row.column()
                    col.enabled = _has_cache
                    clr_op = col.operator(
                        "object.clear_static_deformation",
                        icon="X",
                    )
                    clr_op.group_index = actual_index
                    if _has_cache:
                        n = _df_count(_sd_obj)
                        box.label(
                            text=iface_("Deform cache: {count} frame(s)").format(count=n),
                            icon="FILE_CACHE",
                        )
                    elif (_hint := _static_capture_hint(_sd_obj, context)) is not None:
                        # Capture stays available for any motion it can
                        # record, but only a mesh that changes SHAPE needs one
                        # to encode; say which case this object is, or a
                        # greyed-out or optional button reads as broken.
                        draw_wrapped(
                            box, context, iface_(_hint), icon="INFO", depth=2)
                    elif not has_selection:
                        # No object selected — scan the group for any
                        # assigned mesh that has a deforming modifier
                        # stack so the user knows the controls are
                        # waiting on a row click. Cheap declarative
                        # check (no depsgraph round-trip) since this
                        # runs on every panel redraw.
                        from ...core.utils import has_deforming_modifier_stack
                        resolve_member = assigned_resolver()
                        any_deforms = any(
                            has_deforming_modifier_stack(resolve_member(a))
                            for a in group.assigned_objects
                        )
                        if any_deforms:
                            # [feature] hint:DYNAMICS_PT_Groups.deformable_object_s_detected_select_one
                            draw_hint(
                                box, context, iface_("Deformable object(s) detected; "
                                     "select one from the list above to enable capture"), icon="INFO", depth=2)

                # SAND: "Convert To Solid Particle Mesh" at the group level,
                # directly above Delete Group, so it is discoverable without
                # expanding Material Params. Drawn ALWAYS for SAND groups; the
                # column is greyed out unless the active object is a convertible
                # solid mesh, with an INFO label explaining the disabled state.
                if group.object_type == "SAND":
                    from ...mesh_ops.cleaning_ops import mesh_edit_refusal
                    from .sand_ops import _is_convertible_solid_mesh
                    _sand_obj = active_object(context)
                    _convertible = _is_convertible_solid_mesh(_sand_obj)
                    conv_box = box.box()
                    col = conv_box.column()
                    col.enabled = _convertible and not mesh_edit_refusal()
                    col.operator(
                        "ppf.convert_to_particle_mesh",
                        icon="STICKY_UVS_DISABLE",
                    )
                    if not _convertible:
                        if _sand_obj is None or _sand_obj.type != "MESH" or not _sand_obj.select_get():
                            # [feature] hint:DYNAMICS_PT_Groups.select_a_solid_mesh_to_convert
                            conv_box.label(text="Select a solid mesh to convert", icon="INFO")
                        elif _sand_obj.get("particle_mesh"):
                            # [feature] hint:DYNAMICS_PT_Groups.active_object_is_already_a_particle
                            draw_hint(
                                conv_box, context, iface_("Active object is already a particle mesh"), icon="INFO", depth=2)
                        else:
                            # [feature] hint:DYNAMICS_PT_Groups.active_mesh_has_no_faces_to
                            draw_hint(
                                conv_box, context, iface_("Active mesh has no faces to convert"), icon="INFO", depth=2)

                # Third row: Delete Group button
                row = box.row()
                delete_op = row.operator("object.delete_group", icon="TRASH")
                delete_op.group_index = actual_index

                pin_box = box.box()
                row = pin_box.row()
                row.prop(
                    group,
                    "show_pin",
                    icon="TRIA_DOWN" if group.show_pin else "TRIA_RIGHT",
                    emboss=False,
                    icon_only=True,
                )
                if group.object_type == "STATIC":
                    row.label(text="Transform", icon="DRIVER")
                elif group.object_type == "PDRD":
                    row.label(text="Pins & Motion", icon="PINNED")
                else:
                    row.label(text="Pins", icon="PINNED")
                if group.show_pin and group.object_type == "STATIC":
                    _draw_static_ops(pin_box, group, actual_index)
                if group.show_pin and group.object_type == "PDRD":
                    _draw_pdrd_pins(pin_box, group, actual_index, context)
                if group.show_pin and group.object_type not in ("STATIC", "PDRD"):
                    col = pin_box.column()
                    row = col.row()
                    row.prop(group, "pin_vertex_group_items", text="")
                    add_pin_op = row.operator(
                        "object.add_pin_vertex_group",
                        icon="ADD",
                        text="Add",
                    )
                    add_pin_op.group_index = actual_index
                    row = col.row()
                    remove_enabled = (
                        0
                        <= group.pin_vertex_groups_index
                        < len(group.pin_vertex_groups)
                    )
                    sub = row.row()
                    sub.enabled = remove_enabled
                    remove_pin_op = sub.operator(
                        "object.remove_pin_vertex_group",
                        icon="REMOVE",
                    )
                    remove_pin_op.group_index = actual_index
                    sub = row.row()
                    sub.enabled = remove_enabled
                    rename_pin_op = sub.operator(
                        "object.rename_pin_vertex_group",
                        icon="SORTALPHA",
                        text="Rename",
                    )
                    rename_pin_op.group_index = actual_index
                    create_pin_op = row.operator(
                        "object.create_pin_vertex_group",
                        icon="ADD",
                        text="Create",
                    )
                    create_pin_op.group_index = actual_index
                    col.template_list(
                        "OBJECT_UL_PinVertexGroupsList",
                        "",
                        group,
                        "pin_vertex_groups",
                        group,
                        "pin_vertex_groups_index",
                    )
                    # Size + reorder buttons share one row. Pin order matters:
                    # lower in the list wins for vertices shared by overlapping
                    # pins.
                    row = col.row(align=True)
                    row.prop(group, "pin_overlay_size", text="Size")
                    sub = row.row(align=True)
                    sub.enabled = can_move(
                        group.pin_vertex_groups, group.pin_vertex_groups_index, -1)
                    up = sub.operator(
                        "object.move_pin_vertex_group", icon="TRIA_UP", text="")
                    up.group_index = actual_index
                    up.direction = -1
                    sub = row.row(align=True)
                    sub.enabled = can_move(
                        group.pin_vertex_groups, group.pin_vertex_groups_index, 1)
                    down = sub.operator(
                        "object.move_pin_vertex_group", icon="TRIA_DOWN", text="")
                    down.group_index = actual_index
                    down.direction = 1
                    # Resolve selected pin's object UUID for edit-mode gating.
                    from ...core.uuid_registry import get_object_uuid
                    _pin_idx = group.pin_vertex_groups_index
                    _pin_obj_uuid = ""
                    if 0 <= _pin_idx < len(group.pin_vertex_groups):
                        _pin_obj_uuid = group.pin_vertex_groups[_pin_idx].object_uuid or ""
                    _editing_pin_obj = False
                    if (
                        context_mode(context) in ("EDIT_MESH", "EDIT_CURVE", "EDIT_CURVES")
                        and context_edit_object(context)
                    ):
                        _editing_pin_obj = (
                            _pin_obj_uuid != ""
                            and get_object_uuid(context_edit_object(context)) == _pin_obj_uuid
                        )
                    if _editing_pin_obj:
                        row = col.row(align=True)
                        sel_op = row.operator("object.select_pin_vertices", icon="RESTRICT_SELECT_OFF")
                        sel_op.group_index = actual_index
                        desel_op = row.operator("object.deselect_pin_vertices", icon="RESTRICT_SELECT_ON")
                        desel_op.group_index = actual_index
                        row = col.row(align=True)
                        # Hair Curves points take no keyframes, so a hair
                        # pin moves through Capture Deformation alone.
                        row.enabled = context_edit_object(context).type != "CURVES"
                        mk_op = row.operator("object.make_pin_keyframe", icon="KEYFRAME")
                        mk_op.group_index = actual_index
                        dk_op = row.operator("object.delete_pin_keyframes", icon="KEYFRAME_HLT")
                        dk_op.group_index = actual_index
                    pin_idx = group.pin_vertex_groups_index
                    if 0 <= pin_idx < len(group.pin_vertex_groups):
                        pin_item = group.pin_vertex_groups[pin_idx]

                        # Capture Deformation row for the selected pin.
                        # Always drawn (just like the use_pin_duration /
                        # use_pull rows below) so users discover the
                        # feature exists; per-button ``enabled`` flags
                        # gate actual use on the preconditions. Status
                        # label below reports the live reason for the
                        # current enabled state.
                        from ...core.pin_follow import follows as _follows
                        from .pin_capture_ops import (
                            pin_captured_frame_count as _pin_cap_count,
                            pin_has_captured_anim as _pin_has_cap,
                            pin_object_supports_capture as _pin_supports_cap,
                        )
                        from ...core.uuid_registry import (
                            resolve_pin as _resolve_pin,
                        )
                        try:
                            _pin_obj = _resolve_pin(pin_item)
                        except ValueError:
                            _pin_obj = None
                        # The predicate names the object types a capture
                        # reads: a mesh, or Hair Curves.
                        _pin_follows = _follows(pin_item)
                        _pin_can_capture = (
                            _pin_supports_cap(_pin_obj) and not _pin_follows)
                        _pin_has_cache = _pin_has_cap(pin_item)
                        # A pin with a motion of its own follows nothing; one
                        # that follows can always be cleared.
                        row = col.row(align=True)
                        row.enabled = _pin_follows or not len(pin_item.operations)
                        row.prop(pin_item, "follow_surface", icon="MOD_SHRINKWRAP")
                        note = status_notes.pin_follow_note(group, pin_item, _pin_obj)
                        if note is not None:
                            status_notes.draw_note(col, note)
                        row = col.row(align=True)
                        sub = row.column()
                        sub.enabled = _pin_can_capture
                        cap_op = sub.operator(
                            "object.capture_pin_deformation",
                            icon="REC",
                        )
                        cap_op.group_index = actual_index
                        cap_op.pin_index = pin_idx
                        sub = row.column()
                        sub.enabled = _pin_has_cache
                        clr_op = sub.operator(
                            "object.clear_pin_deformation",
                            icon="X",
                        )
                        clr_op.group_index = actual_index
                        clr_op.pin_index = pin_idx
                        if _pin_has_cache:
                            n = _pin_cap_count(pin_item)
                            col.label(
                                text=iface_("Pin cache: {count} frame(s)").format(count=n),
                                icon="FILE_CACHE",
                            )
                        else:
                            note = status_notes.pin_capture_note(
                                group, pin_item, _pin_obj)
                            if note is not None:
                                status_notes.draw_note(col, note)

                        # Opt-in: track the captured deformation as a
                        # time-varying rest pose. Drawn for SOLID; editable only
                        # for a FULL pin (every vertex in the group) with a
                        # capture. A full pin captures the whole mesh, so the
                        # rest pose is the captured deformation directly; a
                        # partial pin cannot (it would tear the unpinned
                        # boundary). Whether the pin is full is an O(N) vertex
                        # scan, so it is not recomputed every redraw: the Refresh
                        # button (re)checks coverage and caches the result on the
                        # pin (full_pin_checked / full_pin_cached). When off, the
                        # capture only pulls/fixes the pins and the rest pose
                        # stays the undeformed shape.
                        if group.object_type == "SOLID":
                            _full_checked = getattr(
                                pin_item, "full_pin_checked", False
                            )
                            _is_full_pin = _full_checked and getattr(
                                pin_item, "full_pin_cached", False
                            )
                            _has_cap = getattr(
                                pin_item, "has_captured_anim", False
                            )
                            row = col.row(align=True)
                            sub = row.column()
                            # Greyed unless a refreshed full pin with a capture.
                            # The prop still shows its real stored value (don't
                            # force it off: the value may be honored once the
                            # user refreshes coverage).
                            sub.enabled = _is_full_pin and _has_cap
                            sub.prop(
                                pin_item, "track_rest_pose_deformation"
                            )
                            refresh_op = row.operator(
                                "object.refresh_full_pin_state",
                                text="",
                                icon="FILE_REFRESH",
                            )
                            refresh_op.group_index = actual_index
                            refresh_op.pin_index = pin_idx
                            note = status_notes.pin_coverage_note(group, pin_item)
                            if note is not None:
                                status_notes.draw_note(col, note)

                        note = status_notes.pin_plasticity_note(group, pin_item)
                        if note is not None:
                            status_notes.draw_note(col, note)

                        row = col.row(align=True)
                        row.prop(pin_item, "use_pin_duration")
                        sub = row.row()
                        sub.enabled = pin_item.use_pin_duration
                        sub.prop(pin_item, "pin_duration")
                        row = col.row(align=True)
                        row.prop(pin_item, "use_pull")
                        sub = row.row()
                        sub.enabled = pin_item.use_pull
                        sub.prop(pin_item, "pull_strength")
                        for note in (
                            status_notes.pin_weight_note(pin_item, _pin_obj),
                            status_notes.pin_order_note(
                                group, pin_idx, pin_item, _pin_obj),
                        ):
                            if note is not None:
                                status_notes.draw_note(col, note)

                        # Fix weight threshold (SOLID hard pins only). Tet
                        # verts whose diffused pin weight reaches this become
                        # hard kinematic fixes; lower-weight verts stay soft.
                        # SOLID-only (the weight field is a tet diffusion) and
                        # irrelevant to pull pins, so disabled when Pull is on.
                        if group.object_type == "SOLID":
                            row = col.row(align=True)
                            row.enabled = not pin_item.use_pull
                            row.prop(pin_item, "fix_weight_threshold")

                        # Per-pin intersection allowance. Drawn for every group
                        # type and always editable: it applies to both pin modes
                        # (a fixed pin's placement is prescribed, a pull pin
                        # holds only as hard as its own force), and whether it
                        # changes anything depends on which faces the pin covers
                        # entirely, which is a per-face question the panel cannot
                        # answer without an O(N) scan on every redraw. The label
                        # below states that scope when the option is on, so the
                        # user is not left expecting it to cover a partly pinned
                        # face.
                        row = col.row(align=True)
                        row.prop(pin_item, "allow_intersection")
                        if pin_item.allow_intersection:
                            # [feature] hint:DYNAMICS_PT_Groups.fully_pinned_faces_pass_through_partly
                            draw_hint(
                                col, context, iface_("Fully pinned faces pass through; "
                                     "partly pinned ones still collide"), icon="INFO", depth=2)

                        # Operations list
                        col.separator()
                        ops_row = col.row()
                        ops_row.label(text="Operations:")
                        op = ops_row.operator("object.copy_pin_ops", text="", icon="COPYDOWN")
                        op.group_index = actual_index
                        op = ops_row.operator("object.paste_pin_ops", text="", icon="PASTEDOWN")
                        op.group_index = actual_index
                        # Pin operations profile
                        pin_prof_row = col.row(align=True)
                        _draw_profile_row(pin_prof_row, group, "pin", "object", actual_index)
                        draw_refusal(col, group, "pin_profile_selection")
                        col.template_list(
                            "OBJECT_UL_PinOperationsList", "",
                            pin_item, "operations",
                            pin_item, "operations_index",
                            rows=2,
                        )
                        row = col.row(align=True)
                        add_op = row.operator_menu_enum(
                            "object.add_pin_operation", "op_type",
                            text="Add", icon="ADD",
                        )
                        add_op.group_index = actual_index
                        sub = row.row(align=True)
                        sub.enabled = can_remove(pin_item.operations, pin_item.operations_index)
                        rm_op = sub.operator("object.remove_pin_operation", text="Remove", icon="REMOVE")
                        rm_op.group_index = actual_index
                        sub = row.row(align=True)
                        sub.enabled = can_move(pin_item.operations, pin_item.operations_index, -1)
                        up_op = sub.operator("object.move_pin_operation", text="", icon="TRIA_UP")
                        up_op.group_index = actual_index
                        up_op.direction = -1
                        sub = row.row(align=True)
                        sub.enabled = can_move(pin_item.operations, pin_item.operations_index, 1)
                        dn_op = sub.operator("object.move_pin_operation", text="", icon="TRIA_DOWN")
                        dn_op.group_index = actual_index
                        dn_op.direction = 1

                        # Show selected operation properties
                        op_idx = pin_item.operations_index
                        if 0 <= op_idx < len(pin_item.operations):
                            op = pin_item.operations[op_idx]
                            op_box = col.box()
                            if op.op_type == "MOVE_BY":
                                op_box.prop(op, "delta")
                                row = op_box.row(align=True)
                                row.prop(op, "frame_start")
                                row.prop(op, "frame_end")
                                op_box.prop(op, "transition")
                            elif op.op_type == "SPIN":
                                op_box.prop(op, "spin_center_mode")
                                if op.spin_center_mode == "ABSOLUTE":
                                    op_box.prop(op, "spin_center")
                                    pick = op_box.operator(
                                        "object.pick_center_from_selected",
                                        icon="EYEDROPPER",
                                    )
                                    pick.group_index = actual_index
                                    pick.target = "spin"
                                elif op.spin_center_mode == "MAX_TOWARDS":
                                    op_box.prop(op, "spin_center_direction")
                                    op_box.prop(op, "show_max_towards_spin")
                                elif op.spin_center_mode == "VERTEX":
                                    row = op_box.row(align=True)
                                    row.prop(op, "spin_center_vertex")
                                    pick = row.operator(
                                        "object.pick_vertex_center",
                                        icon="EYEDROPPER",
                                        text="",
                                    )
                                    pick.group_index = actual_index
                                    pick.target = "spin"
                                    op_box.prop(op, "show_vertex_spin")
                                op_box.label(text="Rotation:")
                                op_box.prop(op, "spin_axis")
                                op_box.prop(op, "spin_angular_velocity")
                                op_box.prop(op, "spin_flip")
                                row = op_box.row(align=True)
                                row.prop(op, "frame_start")
                                row.prop(op, "frame_end")
                                op_box.prop(op, "transition")
                            elif op.op_type == "SCALE":
                                op_box.prop(op, "scale_center_mode")
                                if op.scale_center_mode == "ABSOLUTE":
                                    op_box.prop(op, "scale_center")
                                    pick = op_box.operator(
                                        "object.pick_center_from_selected",
                                        icon="EYEDROPPER",
                                    )
                                    pick.group_index = actual_index
                                    pick.target = "scale"
                                elif op.scale_center_mode == "MAX_TOWARDS":
                                    op_box.prop(op, "scale_center_direction")
                                    op_box.prop(op, "show_max_towards_scale")
                                elif op.scale_center_mode == "VERTEX":
                                    row = op_box.row(align=True)
                                    row.prop(op, "scale_center_vertex")
                                    pick = row.operator(
                                        "object.pick_vertex_center",
                                        icon="EYEDROPPER",
                                        text="",
                                    )
                                    pick.group_index = actual_index
                                    pick.target = "scale"
                                    op_box.prop(op, "show_vertex_scale")
                                op_box.label(text="Scaling:")
                                op_box.prop(op, "scale_factor")
                                row = op_box.row(align=True)
                                row.prop(op, "frame_start")
                                row.prop(op, "frame_end")
                                op_box.prop(op, "transition")
                            elif op.op_type == "TORQUE":
                                op_box.prop(op, "torque_axis_component")
                                op_box.prop(op, "torque_magnitude")
                                op_box.prop(op, "torque_flip")
                                row = op_box.row(align=True)
                                row.prop(op, "frame_start")
                                row.prop(op, "frame_end")

                info_box = box.box()
                row = info_box.row()
                row.prop(
                    group,
                    "show_stats",
                    icon="TRIA_DOWN" if group.show_stats else "TRIA_RIGHT",
                    emboss=False,
                    icon_only=True,
                )
                row.label(text="Stats", icon="INFO")
                if group.show_stats:
                    from ...core.uuid_registry import get_object_by_uuid
                    col = info_box.column()
                    # Translated once, not for each object: the rows of 2000
                    # objects took 20 ms of a redraw.
                    verts, faces = str.__str__(iface_("#Vert: {count}")), str.__str__(iface_("#Face: {count}"))
                    for obj in group.assigned_objects:
                        if not obj.included:
                            continue
                        obj_data = get_object_by_uuid(obj.uuid) if obj.uuid else None
                        if obj_data and obj_data.type == "MESH":
                            row = col.row()
                            row.label(text=obj_data.name)
                            row.label(text=verts.format(count=len(obj_data.data.vertices)))
                            row.label(text=faces.format(count=len(obj_data.data.polygons)))

                param_box = box.box()
                row = param_box.row()
                row.prop(
                    group,
                    "show_parameters",
                    icon="TRIA_DOWN" if group.show_parameters else "TRIA_RIGHT",
                    emboss=False,
                    icon_only=True,
                )
                row.label(text="Material Params", icon="MATERIAL")
                op = row.operator("object.copy_material_params", text="", icon="COPYDOWN")
                op.group_index = actual_index
                op = row.operator("object.paste_material_params", text="", icon="PASTEDOWN")
                op.group_index = actual_index
                # Bundled material presets, filtered by this group's Type.
                # Shown only for types that have presets (SHELL/SOLID); other
                # types (PDRD/Rod/Static) omit the row.
                from ...core import material_presets
                if material_presets.has_presets_for(group.object_type):
                    preset_row = param_box.row(align=True)
                    preset_row.prop(
                        group, "material_preset_selection",
                        text="Preset", icon="PRESET",
                    )
                # Material param profile
                mat_profile_row = param_box.row(align=True)
                _draw_profile_row(mat_profile_row, group, "material", "object", actual_index)
                draw_refusal(param_box, group, "material_profile_selection")
                if group.show_parameters:
                    if group.object_type == "SOLID":
                        param_box.prop(group, "solid_model")
                        _material_prop(param_box, group, "solid_density")
                        ym_box = param_box.box()
                        _material_prop(
                            ym_box, group, "solid_young_modulus",
                            text="Young's Modulus (Pa)"
                            if not group.young_mod_density_normalized
                            else "Young's Modulus (Pa/ρ)",
                        )
                        ym_box.prop(group, "young_mod_density_normalized")
                        _material_prop(param_box, group, "solid_poisson_ratio")
                        _material_prop(param_box, group, "shrink")
                        _material_prop(param_box, group, "friction")

                        _draw_contact_distances(param_box, group)
                        _draw_collision_windows(param_box, group, actual_index)
                        _draw_material_maps(param_box, group, actual_index)
                        plast_box = param_box.box()
                        plast_box.prop(group, "enable_plasticity")
                        if group.enable_plasticity:
                            _material_prop(plast_box, group, "plasticity")
                            _material_prop(plast_box, group, "plasticity_threshold")
                        skin_box = param_box.box()
                        skin_box.prop(group, "enable_skin")
                        if group.enable_skin:
                            _material_prop(skin_box, group, "skin_young_modulus")
                            _material_prop(skin_box, group, "skin_poisson_ratio")
                            skin_box.prop(group, "enable_skin_strain_limit")
                            if group.enable_skin_strain_limit:
                                _material_prop(skin_box, group, "skin_strain_limit_percent")
                        _draw_rest_shape(param_box.box(), group)
                        _draw_velocity_keyframes(param_box, group, actual_index, show_angular=True)
                        _draw_lock_translation(param_box, group, actual_index)
                        _draw_tetrahedralizer(param_box, group, actual_index)
                        _draw_damping(param_box, group, include_bending=False)
                        _draw_stitch_stiffness(param_box, group)
                    elif group.object_type == "SHELL":
                        param_box.prop(group, "shell_model")
                        note = status_notes.shell_model_note(group)
                        if note is not None:
                            status_notes.draw_note(param_box, note)
                        _material_prop(param_box, group, "shell_density")
                        ym_box = param_box.box()
                        _material_prop(
                            ym_box, group, "shell_young_modulus",
                            text="Young's Modulus (Pa)"
                            if not group.young_mod_density_normalized
                            else "Young's Modulus (Pa/ρ)",
                        )
                        ym_box.prop(group, "young_mod_density_normalized")
                        _material_prop(param_box, group, "shell_poisson_ratio")
                        _material_prop(param_box, group, "friction")

                        _draw_contact_distances(param_box, group)
                        _draw_collision_windows(param_box, group, actual_index)
                        _material_prop(param_box, group, "bend")
                        _draw_warp_weft(
                            param_box, group, iface_("Bending Stiffness by Direction"),
                            "bend_warp", "bend_weft")
                        _draw_warp_weft(
                            param_box, group, iface_("Stretch Scale by Direction"),
                            "warp_scale", "weft_scale")
                        param_box.prop(group, "enable_shear_ratio")
                        if group.enable_shear_ratio:
                            _material_prop(param_box, group, "shear_ratio")
                        note = status_notes.woven_model_note(group)
                        if note is not None:
                            status_notes.draw_note(param_box, note)
                        note = status_notes.missing_uv_note(group)
                        if note is not None:
                            status_notes.draw_note(param_box, note)
                        shrink_col = param_box.column(align=True)
                        _material_prop(shrink_col, group, "shrink_x")
                        _material_prop(shrink_col, group, "shrink_y")
                        sl_box = param_box.box()
                        sl_box.prop(group, "enable_strain_limit")
                        if group.enable_strain_limit:
                            note = status_notes.shrink_strain_note(group)
                            if note is not None:
                                status_notes.draw_note(sl_box, note)
                            _material_prop(sl_box, group, "strain_limit_percent")
                            _material_prop(sl_box, group, "shear_limit_degrees")
                            if cut_from_pattern(group):
                                sl_box.prop(group, "ease_in")
                                note = status_notes.ease_in_note(group)
                                if note is not None:
                                    status_notes.draw_note(sl_box, note)
                        inf_box = param_box.box()
                        inf_box.prop(group, "enable_inflate")
                        if group.enable_inflate:
                            _material_prop(inf_box, group, "inflate_pressure")
                        _draw_material_maps(param_box, group, actual_index)
                        plast_box = param_box.box()
                        plast_box.prop(group, "enable_plasticity")
                        if group.enable_plasticity:
                            _material_prop(plast_box, group, "plasticity")
                            _material_prop(plast_box, group, "plasticity_threshold")
                        _draw_rest_shape(param_box.box(), group)
                        _draw_shell_bend_rest(param_box.box(), group, actual_index)
                        _draw_velocity_keyframes(param_box, group, actual_index, show_angular=True)
                        _draw_lock_translation(param_box, group, actual_index)
                        _draw_damping(param_box, group, include_bending=True)
                        _draw_stitch_stiffness(param_box, group)
                    elif group.object_type == "ROD":
                        # Rod model is always ARAP, no need to show selection
                        _material_prop(param_box, group, "rod_density")
                        ym_box = param_box.box()
                        _material_prop(
                            ym_box, group, "rod_young_modulus",
                            text="Young's Modulus (Pa)"
                            if not group.young_mod_density_normalized
                            else "Young's Modulus (Pa/ρ)",
                        )
                        ym_box.prop(group, "young_mod_density_normalized")
                        _material_prop(param_box, group, "friction")
                        _material_prop(param_box, group, "length_factor")

                        _draw_contact_distances(param_box, group)
                        _draw_collision_windows(param_box, group, actual_index)
                        _draw_material_maps(param_box, group, actual_index)
                        bend_box = param_box.box()
                        bend_box.label(text="Bend")
                        _material_prop(bend_box, group, "bend")
                        bend_box.prop(group, "bend_rest_angle_source")
                        if group.bend_rest_angle_source == "FROM_REFERENCE":
                            _draw_bend_reference(bend_box, group, actual_index)
                        sl_box = param_box.box()
                        sl_box.prop(group, "enable_strain_limit")
                        if group.enable_strain_limit:
                            _material_prop(sl_box, group, "strain_limit_percent")
                        _draw_bend_plasticity(param_box.box(), group)
                        _draw_velocity_keyframes(param_box, group, actual_index)
                        _draw_lock_translation(param_box, group, actual_index)
                        _draw_damping(param_box, group, include_bending=True)
                    elif group.object_type == "PDRD":
                        # PDRD bodies move exactly rigidly via a single
                        # best-fit rigid transform shared by the whole
                        # body. No internal elastic terms, no plasticity,
                        # no bending.
                        _material_prop(param_box, group, "pdrd_density")
                        _material_prop(param_box, group, "pdrd_restitution")
                        _material_prop(param_box, group, "friction")

                        # Hinge is per object: expandable box with an object
                        # pulldown (like Velocity Overwrite) to focus a body
                        # and edit its axle. A PDRD group can hold several
                        # bodies (a gear train), each pinned on its own axle.
                        hinge_box = param_box.box()
                        hdr = hinge_box.row()
                        hdr.prop(
                            group,
                            "show_pdrd_hinge",
                            icon="TRIA_DOWN" if group.show_pdrd_hinge else "TRIA_RIGHT",
                            emboss=False,
                            icon_only=True,
                        )
                        hdr.label(text="Hinge", icon="DRIVER_ROTATIONAL_DIFFERENCE")
                        if group.show_pdrd_hinge:
                            hinge_box.prop(group, "pdrd_hinge_visualize")
                            hinge_box.prop(group, "pdrd_hinge_object_selection", text="")
                            hinge_assigned = get_assigned_by_selection_uuid(
                                group, "pdrd_hinge_object_selection"
                            )
                            if hinge_assigned is not None:
                                hinge_box.prop(hinge_assigned, "pdrd_hinge_enable")
                                sub = hinge_box.row()
                                sub.enabled = hinge_assigned.pdrd_hinge_enable
                                sub.prop(hinge_assigned, "pdrd_hinge_axis")

                        _draw_contact_distances(param_box, group)
                        _draw_collision_windows(param_box, group, actual_index)
                        _draw_velocity_keyframes(
                            param_box, group, actual_index, show_angular=True,
                            label="Velocity (free launch)",
                        )
                        _draw_lock_translation(param_box, group, actual_index)
                    elif group.object_type == "SAND":
                        # SAND bodies are a faceless cloud of loose vertices
                        # (grain centers). The grains share one radius and a
                        # per-particle mass, plus an inter-grain friction.
                        # The grain radius is chosen at Convert time and the
                        # non-overlapping seed spacing is derived from it, so it
                        # is shown read-only here: editing it after seeding could
                        # push grains inside each other's contact skin.
                        from ...models.groups import sand_radius_source_object

                        # Draw the locked grain radius as a read-only (disabled)
                        # field, mirroring the editable Particle Mass field
                        # below, rather than a plain label. Prefer the stamped
                        # value on the first converted object so the field shows
                        # the true locked radius; fall back to the group property
                        # before any object is converted.
                        radius_obj = sand_radius_source_object(group)
                        radius_row = param_box.row()
                        radius_row.enabled = False
                        if radius_obj is not None:
                            radius_row.prop(
                                radius_obj,
                                '["grain_radius"]',
                                text="Grain Radius (m)",
                            )
                        else:
                            radius_row.prop(group, "sand_grain_radius")
                        # [feature] hint:DYNAMICS_PT_Groups.grain_radius_is_locked_at_convert
                        param_box.label(
                            text="Grain radius is locked at convert", icon="INFO"
                        )
                        note = status_notes.sand_radius_note(group)
                        if note is not None:
                            status_notes.draw_note(param_box, note)
                        _material_prop(param_box, group, "sand_particle_mass")
                        _material_prop(param_box, group, "sand_friction")
                        # The grain radius doubles as the contact offset (the
                        # grain's physical skin); the contact gap is the extra
                        # barrier activation distance on top.
                        contact_box = param_box.box()
                        _material_prop(contact_box, group, "contact_gap")
                        # [feature] hint:DYNAMICS_PT_Groups.grain_radius_is_the_contact_offset
                        contact_box.label(
                            text="Grain radius is the contact offset", icon="INFO"
                        )
                        _draw_lock_translation(param_box, group, actual_index)
                        # The "Convert To Solid Particle Mesh" button lives at the
                        # group level (above Delete Group), not here, so it stays
                        # visible without expanding this section.
                    else:  # STATIC
                        _material_prop(param_box, group, "friction")

                        soft_box = param_box.box()
                        soft_box.prop(group, "enable_soft_constraint")
                        if group.enable_soft_constraint:
                            soft_box.prop(group, "soft_constraint_stiffness")

                        _draw_contact_distances(param_box, group)

                    # Outside the type chain on purpose: both tolerances apply
                    # to every group type.
                    _draw_intersection_allowances(param_box, group, actual_index)

                    # The scene's force fields reach every simulated type; a
                    # STATIC collider follows its authored motion and ignores
                    # them, so it has no weight to set.
                    if group.object_type != "STATIC":
                        ff_row = param_box.row()
                        ff_row.prop(group, "force_field_weight", icon="FORCE_FORCE")

                    _draw_fluid_sim_pick(
                        param_box, get_addon_data(context.scene).state, group)

                    # The map list is drawn by the SOLID, SHELL and ROD
                    # branches above. A group whose type was changed
                    # afterwards keeps its rows, and they still reach the
                    # encoder, so they are drawn here too rather than
                    # becoming unreachable state.
                    if group.object_type not in ("SOLID", "SHELL", "ROD") and len(
                        group.material_maps
                    ):
                        _draw_material_maps(param_box, group, actual_index)


# [feature] panel:SNAPMERGE_PT_SnapAndMerge
class SNAPMERGE_PT_SnapAndMerge(Panel):
    bl_label = "Snap and Merge"
    bl_idname = "SNAPMERGE_PT_SnapAndMerge"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = get_category_name()
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return has_addon_data(context.scene)

    @with_object_index
    def draw(self, context):
        layout = self.layout
        from ...nodes.editor import draw_graph_notice

        draw_graph_notice(layout, context)

        # Snap to Vertices box
        snap_box = layout.box()
        snap_box.label(text="Snap To Nearby Vertices")

        # Object A dropdown
        col = snap_box.column(align=True)
        col.label(text="Object A (moves):")
        row = col.row(align=True)
        row.prop(get_addon_data(context.scene).state, "snap_object_a", text="")
        op = row.operator("object.pick_snap_object", text="", icon="EYEDROPPER")
        op.target = "A"

        # Object B dropdown
        col.label(text="Object B (target):")
        row = col.row(align=True)
        row.prop(get_addon_data(context.scene).state, "snap_object_b", text="")
        op = row.operator("object.pick_snap_object", text="", icon="EYEDROPPER")
        op.target = "B"

        # Snap button
        row = snap_box.row()
        row.operator("object.snap_to_vertices", icon="SNAP_ON")

        # Merge pairs and explicit snap-authored stitch anchors
        state = get_addon_data(context.scene).state
        if len(state.merge_pairs) > 0:
            merge_box = layout.box()
            merge_box.label(text="Merge Pairs")

            merge_box.template_list(
                "OBJECT_UL_MergePairsList",
                "",
                state,
                "merge_pairs",
                state,
                "merge_pairs_index",
            )

            row = merge_box.row()
            row.enabled = 0 <= state.merge_pairs_index < len(state.merge_pairs)
            row.operator("object.resnap_merge_pair", icon="FILE_REFRESH")
            row = merge_box.row()
            row.enabled = 0 <= state.merge_pairs_index < len(state.merge_pairs)
            row.operator("object.remove_merge_pair", icon="REMOVE")

            # Every supported pair is a soft, mass-scaled stitch now, so the
            # stitch stiffness applies to all of them (shell-shell, rod-rod,
            # rod-shell, and the solid-involved pairs alike), not just when a
            # solid is involved.
            idx = state.merge_pairs_index
            if 0 <= idx < len(state.merge_pairs):
                pair = state.merge_pairs[idx]
                type_a = type_b = ""
                uuid_a, uuid_b = pair.object_a_uuid, pair.object_b_uuid
                for group in iterate_active_object_groups(context.scene):
                    for assigned in group.assigned_objects:
                        uuid = assigned.uuid
                        if uuid_a and uuid == uuid_a:
                            type_a = group.object_type
                        elif uuid_b and uuid == uuid_b:
                            type_b = group.object_type
                welds = False
                if pair_supports_weld(type_a, type_b):
                    from ...mesh_ops.merge_ops import pair_is_sewn

                    if pair_is_sewn(pair):
                        merge_box.prop(pair, "weld", text=iface_("Bends as One"))
                    else:
                        merge_box.prop(pair, "weld")
                    # A sewn pair stays a soft stitch, so its stiffness applies.
                    welds = pair.weld and not pair_is_sewn(pair)
                if pair_supports_cross_stitch(type_a, type_b):
                    row = merge_box.row()
                    row.enabled = not welds
                    row.prop(pair, "stitch_stiffness")
                # Why this pair's stitch cannot reach the solver, from the
                # function the Transfer check and the encoder refuse with.
                from ...mesh_ops.merge_ops import merge_pair_problem
                problem = merge_pair_problem(context.scene, pair)
                if problem is not None:
                    merge_box.label(text=problem, icon="ERROR")

        # Global (not per-pair): post-snap exact join applied on fetch.
        # Drawn outside the Merge Pairs box because it governs every stitch.
        layout.prop(state, "post_snap_exactly")


# [feature] panel:UTILITY_PT_UtilityTools
class UTILITY_PT_UtilityTools(Panel):
    bl_label = "Mesh Repair"
    bl_idname = "UTILITY_PT_UtilityTools"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = get_category_name()
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return has_addon_data(context.scene)

    @with_object_index
    def draw(self, context):
        from ...mesh_ops.cleaning_ops import draw_mesh_cleaning
        from ...mesh_ops.intersection_ops import draw_intersection_correction
        from ...mesh_ops.shell_intersection_ops import (
            draw_shell_intersection_correction,
        )

        layout = self.layout

        draw_mesh_cleaning(layout, context)

        tri_box = layout.box()
        tri_box.label(text="Symmetric Triangulate")
        # [feature] hint:UTILITY_PT_UtilityTools.poke_each_quad_into_a_4
        draw_hint(
            tri_box, bpy.context, iface_("Poke each quad into a 4-triangle fan (mirror-symmetric)."))
        n_mesh = sum(1 for o in selected_objects(context) if o.type == "MESH")
        from ...mesh_ops.cleaning_ops import mesh_edit_refusal

        col = tri_box.column()
        col.enabled = context_mode(context) == "OBJECT" and n_mesh > 0 and not mesh_edit_refusal()
        col.operator(
            "object.symmetric_triangulate",
            text="Symmetric Triangulate Selected",
            icon="MOD_TRIANGULATE",
        )
        if context_mode(context) != "OBJECT":
            tri_box.label(text="Switch to Object Mode", icon="INFO")
        elif n_mesh == 0:
            # [feature] hint:UTILITY_PT_UtilityTools.select_one_or_more_mesh_objects
            tri_box.label(text="Select one or more mesh objects", icon="INFO")
        else:
            tri_box.label(text=iface_("{count} mesh object(s) selected").format(count=n_mesh), icon="CHECKMARK")

        draw_intersection_correction(layout, context)
        draw_shell_intersection_correction(layout, context)


# [feature] panel:VISUALIZATION_PT_Visualization
class VISUALIZATION_PT_Visualization(Panel):
    bl_label = "Visualization"
    bl_idname = "VISUALIZATION_PT_Visualization"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = get_category_name()
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 100

    @classmethod
    def poll(cls, context):
        return has_addon_data(context.scene)

    def draw(self, context):
        layout = self.layout
        state = get_addon_data(context.scene).state
        layout.prop(state, "hide_pins")
        layout.prop(state, "hide_arrows")
        layout.prop(state, "hide_overlay_colors")
        layout.prop(state, "hide_snaps")
        layout.prop(state, "hide_pin_operations")


classes = (
    MAIN_PT_SceneConfiguration,
    DYNAMICS_PT_Groups,
    SNAPMERGE_PT_SnapAndMerge,
    UTILITY_PT_UtilityTools,
    VISUALIZATION_PT_Visualization,
)


def _remove_stitch_cache_handler():
    # By name, so a copy left by an earlier generation of this module after a
    # reload goes too.
    handlers = bpy.app.handlers.depsgraph_update_post
    for h in list(handlers):
        if getattr(h, "__name__", "") == "_drop_stitch_cache_on_geometry_update":
            handlers.remove(h)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    _remove_stitch_cache_handler()
    bpy.app.handlers.depsgraph_update_post.append(
        _drop_stitch_cache_on_geometry_update
    )


def unregister():
    _remove_stitch_cache_handler()
    _stitch_cache.clear()
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
