# File: solver.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import functools
import os
import shutil
import threading

import bpy  # pyright: ignore

from bpy.props import BoolProperty, IntProperty  # pyright: ignore
from bpy.types import (  # pyright: ignore
    Operator,
    Panel,
)
from ..i18n.text import iface_, join, tip_

from ..core import selection
from ..core.animation import (
    apply_animation_targets,
    capture_animation_targets,
    clear_animation_data,
    prepare_animation_targets,
)
from ..core import encode_progress, start_marks
from ..core.op_reports import told
from ..core.deferred import once
from ..core.sliced_run import WAIT
from ..core.stepped_op import SteppedOperator
from ..core.async_op import AsyncOperator, StageAbort
from .dynamics.job_outcomes import (
    FETCH,
    RECAPTURE_ALL,
    clear_outcome,
    record_canceled,
    report_outcome,
    start_fetch,
)
from ..core.client import RemoteStatus
from ..core.client import communicator as com
from ..core.client import (
    foreign_upload_and_no_objects,
    no_object_in_a_group,
    holds_foreign_upload,
    upload_mismatch,
)
from ..core.derived import is_server_busy_from_response as is_running
from ..core.facade import engine
from ..core.pc2 import lead_in_keys_refusal
from ..core.encoder import resolve_start_frame
from ..core.encoder.steps import drain
from ..core.force_field import upload_refusal
from ..core.module import Cbor2NotInstalledError, cbor2_available
from ..core.encoder.mesh import compute_data_hash, encode_obj_steps
from ..core.encoder.params import compute_param_hash, encode_param_steps
from ..core.pc2 import (
    CACHE_FOLDER_KEY,
    is_capture_cache_name,
    refresh_curves_at_current_frame,
    unload_curve_cache,
    MODIFIER_NAME,
    assigned_uuids_in_active_groups,
    find_orphan_solver_caches,
    get_pc2_dir,
    get_pc2_path,
    object_pc2_key_readonly,
    remove_orphan_solver_cache,
    remove_orphan_curve_playback,
)
from ..core.file_identity import same_file
from ..core.uuid_registry import get_object_uuid, object_index, with_object_index
from ..core.utils import (
    attach_modal,
    get_category_name,
    own_timer_event,
    redraw_all_areas,
    ui_scale,
)
from ..models.groups import (
    get_addon_data,
    has_addon_data,
    has_simulatable_dynamics,
    iterate_active_object_groups,
)
from .geometry_cleanup_ops import popup_transfer_error
from .state import blender_frame_to_checkpoint, checkpoint_to_blender_frame
from .dynamics import job_scene
from .dynamics.force_field_status import draw_wrapped
from .dynamics.utils import unregister_classes
from .dynamics.force_field_status import draw_hint, draw_wrapped
from .dynamics.bake_ops import (
    bake_progress_snapshot,
    is_bake_running,
    offline_unfetched_frame_count,
    unfetched_frame_count,
)
from .dynamics.pin_capture_ops import (
    is_pin_capture_running,
    pin_capture_progress_snapshot,
)
from .dynamics.static_deform_ops import (
    capture_progress_snapshot,
    capture_refusal,
    capture_start_refusal,
    is_capture_running,
    scene_job_refusal,
)
from ..core.availability import not_taken_up, refuse_when_unavailable

# Shared wire payload and user-facing message for a remote-data delete.
# Referenced by both TransferRequestMixin.request_delete and
# SOLVER_OT_DeleteRemoteData.execute so the literals stay in one place.
_DELETE_QUERY = {"request": "delete"}
_DELETE_MESSAGE = "Deleting Remote Data..."

# Character width of the ASCII progress-bar fallback used when the Blender
# build lacks the native ``UILayout.progress`` widget. Shared by the bake,
# capture, and pin-capture progress blocks via ``_ascii_bar``.
_ASCII_BAR_WIDTH = 20


def _ascii_bar(factor: float) -> str:
    """Render a ``factor`` in ``[0, 1]`` as a fixed-width ASCII progress bar
    like ``[#####...............]`` for builds without ``progress``."""
    filled = int(round(factor * _ASCII_BAR_WIDTH))
    return "[" + "#" * filled + "." * (_ASCII_BAR_WIDTH - filled) + "]"


def _draw_progress(layout, done, total, status_text, icon, abort_op):
    """Draw one progress block (status label, native ``progress`` bar with an
    ASCII fallback, and an abort operator) into a fresh sub-box of ``layout``.

    Shared by the bake, capture, and pin-capture sites so the divide-by-zero
    guard and the ``progress``-widget fallback live in one place.
    """
    factor = (done / total) if total > 0 else 0.0
    prog_box = layout.box()
    prog_box.label(text=status_text, icon=icon)
    label_text = f"{int(factor * 100)}% ({done}/{total})"
    try:
        prog_box.progress(factor=factor, type="BAR", text=label_text)
    except (AttributeError, TypeError):
        bar = _ascii_bar(factor)
        prog_box.label(text=f"{bar} {label_text}")
    prog_box.operator(abort_op, icon="X")


def _find_missing_pc2_paths(context) -> list[str]:
    """Every referenced-but-missing PC2 path, in deterministic order.

    Two kinds of reference, both scoped to objects assigned to an ACTIVE
    object group:
      * MESH with ``ContactSolverCache``: ``mod.filepath`` resolved via
        ``bpy.path.abspath`` — the file Blender plays back.
      * CURVE: the basename-derived ``get_pc2_path(key)`` — curves have no
        modifier, playback reads this path directly.
      * Hair Curves with ``ContactSolverCache``: the same canonical path.
        Its modifier is a Geometry Nodes group holding no path, and playback
        reads the file by key as it does for a curve.
    A CURVE counts as evidence of a solve through the data folder recorded
    on it (``CACHE_FOLDER_KEY``), so a scene of curves alone is reported too.

    An absent directory lists as empty; any other listing failure raises
    ``OSError``.

    The scope is load-bearing, and it is the same scope
    ``scene_has_solver_cache`` takes. A ``ContactSolverCache`` outlives its
    group membership: duplicating a simulated object copies the modifier
    onto a copy that belongs to no group, and pointing that copy at a file
    that does not exist is enough to raise this warning. Clear Local
    Animation only clears assigned objects, so an unscoped warning names a
    path that nothing in the UI can act on, and it stays on screen for the
    life of the file.

    Gated on ``bpy.data.filepath`` (path resolution is meaningless for
    an unsaved scene) and on at least one assigned object carrying such
    evidence that a sim has been run, otherwise absent PC2 files are the
    expected state for a fresh project.
    """
    if not bpy.data.filepath:
        return []

    # Fast common-case gate: this warning exists for the "data folder
    # moved/gone" case (a rename or OS-copy of the .blend leaves the current
    # project's PC2 directory empty). So if that directory holds ANY solve
    # cache file (a captured deformation, which a Save As carries along, is
    # none), the data is present and nothing is missing -- return immediately
    # without touching a single object. ``os.scandir`` + ``any`` early-exits
    # on the first ``.pc2`` entry, so this is ~one cheap syscall instead of
    # the O(objects) scan below, which now runs ONLY in the rare folder-gone
    # state (exactly when the enumerated list is actually wanted for display).
    try:
        with os.scandir(get_pc2_dir()) as _it:
            if any(
                _e.name.endswith(".pc2") and not is_capture_cache_name(_e.name)
                for _e in _it
            ):
                return []
    except FileNotFoundError:
        pass  # directory absent -> fall through and enumerate what's missing

    # Collect every referenced PC2 path in deterministic order first, then
    # resolve existence with ONE directory listing per referenced directory
    # rather than an ``os.path.exists`` per file.
    candidates: list[str] = []
    saw_modifier = False
    active_uuids = assigned_uuids_in_active_groups(context.scene)
    for obj in bpy.data.objects:
        if obj.type == "CURVES":
            if obj.modifiers.get(MODIFIER_NAME) is None:
                continue
            key = object_pc2_key_readonly(obj)
            if key not in active_uuids:
                continue
            saw_modifier = True
            candidates.append(get_pc2_path(key))
            continue
        if obj.type != "MESH":
            continue
        mod = obj.modifiers.get(MODIFIER_NAME)
        if mod is None or not mod.filepath:
            continue
        # Read-only key: draw must never mutate, and the side-effecting
        # variant runs an O(N) duplicate scan per object (O(N^2) overall,
        # ~0.6s on a 1.6k-object scene). An object that owns a cache was
        # already assigned a UUID at capture time, so an empty key here
        # means "no cache", and it is not in the assigned set either.
        key = object_pc2_key_readonly(obj)
        if key not in active_uuids:
            continue
        saw_modifier = True
        # Modifier's stored filepath — what MESH_CACHE plays back from.
        candidates.append(bpy.path.abspath(mod.filepath))
        # Basename-derived canonical path — what the overlay/heal/bake
        # code paths read. Diverges from mod.filepath after a rename or
        # OS-copy of the .blend (mod.filepath still points at the old
        # data/<basename>/ folder, canonical now targets the new one).
        candidates.append(get_pc2_path(key))

    curves = [
        obj for obj in bpy.data.objects
        if obj.type == "CURVE" and get_object_uuid(obj) in active_uuids
    ]
    if not saw_modifier and not any(CACHE_FOLDER_KEY in obj for obj in curves):
        return []
    candidates.extend(get_pc2_path(get_object_uuid(obj)) for obj in curves)

    # Resolve existence per directory: one os.listdir() per unique dir, then
    # membership in that set (an absent dir lists as empty -> all missing,
    # matching the prior os.path.exists semantics). Order/dedup preserved so
    # ``missing[0]`` stays the first referenced path.
    listings: dict[str, set] = {}
    missing: list[str] = []
    seen: set[str] = set()
    for path in candidates:
        if not path or path in seen:
            continue
        seen.add(path)
        directory = os.path.dirname(path)
        names = listings.get(directory)
        if names is None:
            try:
                names = set(os.listdir(directory))
            except FileNotFoundError:
                names = set()
            listings[directory] = names
        if os.path.basename(path) not in names:
            missing.append(path)

    return missing


def _detect_pc2_basename_mismatch(context):
    """``(old_name, new_name)`` when every ``ContactSolverCache`` modifier
    points into a single ``data/<old_name>/`` folder that differs from
    the current .blend basename, else ``None``.

    A Curve or Hair Curves object names its folder in ``CACHE_FOLDER_KEY``.
    It counts only while its cache is in that folder and not in the current
    one.

    Fires only on the unambiguous "rename / OS-copy of the .blend"
    shape: one old prefix across all modifiers, current basename is
    the new one, old folder still on disk (so a migration can actually
    move or copy it). Ambiguous states (mixed prefixes, modifiers
    pointing outside ``<blend_dir>/data/``) return ``None``.

    Reads the same assigned-in-an-active-group scope as
    :func:`_find_missing_pc2_paths`, whose warning this button appears
    under: a modifier on an unassigned copy is not this project's data, and
    letting one vote here would either invent a second prefix and suppress
    the button, or offer to migrate a folder on the strength of a cache
    nothing is simulating.
    """
    if not bpy.data.filepath:
        return None
    blend_dir = os.path.dirname(bpy.data.filepath)
    current = os.path.splitext(os.path.basename(bpy.data.filepath))[0]
    expected_root = os.path.join(blend_dir, "data")
    active_uuids = assigned_uuids_in_active_groups(context.scene)

    old_names: set[str] = set()
    for obj in bpy.data.objects:
        if obj.type in ("CURVE", "CURVES"):
            name = obj.get(CACHE_FOLDER_KEY)
            uid = get_object_uuid(obj)
            if (name and uid in active_uuids
                    and not os.path.isfile(get_pc2_path(uid))
                    and os.path.isfile(os.path.join(
                        expected_root, name, f"{uid}.pc2"))):
                old_names.add(name)
            continue
        if obj.type != "MESH":
            continue
        mod = obj.modifiers.get(MODIFIER_NAME)
        if mod is None or not mod.filepath:
            continue
        if object_pc2_key_readonly(obj) not in active_uuids:
            continue
        # The folder name as the modifier writes it: realpath would answer
        # with the case on disk (Windows does), which hides a folder renamed
        # only in case. Links are resolved on the root above it alone.
        parent = os.path.dirname(os.path.normpath(bpy.path.abspath(mod.filepath)))
        if not same_file(os.path.dirname(parent), expected_root):
            continue
        name = os.path.basename(parent)
        if name:
            old_names.add(name)

    if len(old_names) != 1:
        return None
    (old_name,) = old_names
    if old_name == current:
        return None
    if not os.path.isdir(os.path.join(blend_dir, "data", old_name)):
        return None
    return (old_name, current)


def mesh_topology_stale_message(context) -> str:
    """The line Run, Resume and Fetch All report when the mesh hash stored at
    last transfer no longer matches the current scene, or "" when it does (or
    none was stored)."""
    try:
        state = get_addon_data(context.scene).state
        return state.validate_mesh_hash(context)
    except Exception as exc:
        return iface_("The mesh topology check failed: {error}").format(error=exc)


# What the latest topology check of a Run, a Resume or a Fetch All said.
_topology_said = ""


def topology_said() -> str:
    """The line the Run, Resume or Fetch All pressed last reported on the mesh
    topology, or "": the tools that press one carry it in their reply, which
    asked the scene a second time before."""
    return _topology_said


def _say_topology(op, msg: str) -> None:
    """Report *msg*, what a topology check found, and keep it."""
    global _topology_said
    _topology_said = msg
    if msg:
        op.report({"WARNING"}, msg)
        from ..models.console import console
        console.write(f"[Mesh hash] {msg}")


# What the latest Transfer, Update Params, Run or Resume said of the wind.
_wind_said = ""


def wind_said() -> str:
    """The line that press reported on groups the wind does not move, or ""."""
    return _wind_said


# The same of Sand members that are not particle meshes.
_sand_said = ""


def sand_said() -> str:
    """The line that press reported on sand meshes with faces, or ""."""
    return _sand_said


def _say_sand(op, context) -> None:
    """Warn where a Sand group holds a mesh whose faces its grains pull apart."""
    global _sand_said
    from ..core import sand_mesh

    names = sand_mesh.members_in_scene(context.scene)
    _sand_said = ""
    if names:
        _sand_said = iface_(sand_mesh.WARNING).format(names=sand_mesh.quoted(names))
        op.report({"WARNING"}, _sand_said)
        from ..models.console import console
        console.write(_sand_said)


def _say_wind(op, context) -> None:
    """Warn where the wind is on and a group has nothing it can push."""
    global _wind_said
    from ..core import wind_reach

    names = wind_reach.unmoved_in_scene(context.scene)
    _wind_said = ""
    if names:
        _wind_said = iface_(wind_reach.WARNING).format(groups=wind_reach.quoted(names))
        op.report({"WARNING"}, _wind_said)
        from ..models.console import console
        console.write(_wind_said)


# What the latest of those presses said of inflated seams.
_inflation_said = ""


def inflation_said() -> str:
    """The line that press reported on sewn pieces inflation cannot puff, or ""."""
    return _inflation_said


def _say_inflation(op, context) -> None:
    """Warn where inflation pushes two sewn pieces the same way."""
    global _inflation_said
    from ..core import inflate_fronts

    pairs = inflate_fronts.unpuffed_in_scene(context.scene)
    _inflation_said = ""
    if pairs:
        _inflation_said = iface_(inflate_fronts.WARNING).format(pairs=pairs)
        op.report({"WARNING"}, _inflation_said)
        from ..models.console import console
        console.write(_inflation_said)


def changed_objects(scene) -> list:
    """The names of the objects that Run would find changed since the last
    Transfer, as far as a redraw can tell (``core.edit_record``)."""
    from ..core import edit_record

    return edit_record.changed_since_transfer(scene)


def _geometry_units(context) -> int:
    """About how many steps a geometry encode of the scene takes, for the
    progress bar: each object is checked, summed up, tested and encoded."""
    return 6 * sum(
        len(group.assigned_objects)
        for group in iterate_active_object_groups(context.scene))


# About the steps of a parameter encode that samples no frames.
_PARAM_UNITS = 8


def _warn_if_mesh_topology_stale_steps(op, context):
    """:func:`_warn_if_mesh_topology_stale` in steps (``steps.drain``)."""
    try:
        state = get_addon_data(context.scene).state
        msg = yield from state.validate_mesh_hash_steps(context)
    except Exception as exc:
        msg = iface_("The mesh topology check failed: {error}").format(error=exc)
    _say_topology(op, msg)


def _warn_if_mesh_topology_stale(op, context) -> None:
    """Report a WARNING (and log to the Console) when the mesh hash
    stored at last transfer no longer matches the current scene.

    Doesn't block the operation — transfers must remain in the user's
    control — but makes the divergence visible instead of silently
    running the sim on stale geometry."""
    _say_topology(op, mesh_topology_stale_message(context))


def _report_fluid_volumes(op) -> None:
    """Report the size of each Fluid Flow volume the parameter encode just
    read (`core.force_field.volume_report`), before the upload starts.

    A Fluid Flow's volume is read at every solve frame and travels in the
    parameters, so it is what makes them large; the figure is said before
    the transfer rather than discovered as a slow one.
    """
    from ..core import force_field as ff
    from ..models.console import console

    for entry in ff.volume_report():
        line = ff.volume_report_line(entry)
        op.report({"INFO"}, line)
        console.write(f"[Force field] {line}")


def _staged_encode_active() -> bool:
    """True while a Transfer/Run staged encode is running its modal stages.

    ``AsyncOperator.start_stages`` publishes an encode-progress run
    synchronously inside ``execute`` but only dispatches to the engine on its
    final stage, so ``engine.state.busy`` (which the action polls otherwise
    rely on to disable each other) stays False for the whole encode window.
    The action operators add ``not _staged_encode_active()`` to their poll so
    a second Transfer / Run / Update Params / Resume cannot start
    while an encode is still staging.
    """
    return encode_progress.is_active()


def _panel_names_connected_project(context) -> bool:
    """Whether the project the panel shows is the one the connection works on.
    They differ when a rename was refused or taken back by undo; an action on
    the server's data would then reach a project the artist is not shown."""
    shown = (get_addon_data(context.scene).state.project_name or "").strip()
    return shown == (com.project_name or "").strip()


def _check_project_name_sync(context, wait: bool = True) -> str:
    """Make the connection work on the project the panel names.

    The connection captures the project name at Connect, and a later rename
    (in the panel, by script or by MCP ``set_scene_parameters``) used to
    leave it on the old one. The server keys every request by name, so the
    connection simply follows the rename (``switch_project``): a Transfer
    after renaming builds the new project with no reconnect. What is refused
    is an empty or invalid name, and switching while the old project still
    has a build, run, transfer or fetch in flight. Returns an error string,
    or an empty string once the connection names the panel's project. With
    ``wait`` False the server's first answer for a switched project is not
    waited for here: the staged operators wait for it in a stage
    (:func:`_project_answer_steps`), with the interface running.
    """
    from ..core.utils import find_invalid_name_char

    state = get_addon_data(context.scene).state
    ui_name = (state.project_name or "").strip()
    runner_name = (com.project_name or "").strip()
    if ui_name == runner_name:
        return ""
    if not ui_name:
        return iface_("The project name is empty")
    bad = find_invalid_name_char(ui_name)
    if bad is not None:
        return iface_(
            "The project name contains {bad}; a project name holds only "
            "letters, digits, '.', '-' and '_', and does not end in '.', "
            "start with '--' or name a Windows device"
        ).format(bad=repr(bad))
    from .state import switch_scene_project

    error = switch_scene_project(state, ui_name)
    if error:
        return error
    from ..models.console import console

    if runner_name:
        # Never connected, nothing was switched: Connect takes the name.
        console.write(
            f"[Project] switched from '{runner_name}' to '{ui_name}'")
    if not wait:
        return ""
    import time

    for _ in _project_answer_steps():
        time.sleep(0.05)
    return _project_unanswered()


def _project_answer_steps():
    """Wait for the connected project's first status response, which carries
    its folder on the solver host, ticking the engine so it is applied. Each
    step waits (``sliced_run.WAIT``); at most ten seconds."""
    import time

    from ..core.facade import tick

    deadline = time.monotonic() + 10.0
    while not com.project_ready() and time.monotonic() < deadline:
        tick()
        yield WAIT


def _project_unanswered() -> str:
    """Why the action cannot go on for want of the project's first answer,
    or ""."""
    if com.project_ready():
        return ""
    return iface_(
        "Switched to project '{name}', but the server has not answered "
        "for it yet. Try again in a moment."
    ).format(name=com.project_name)


def _stage_project_answer(context):
    """The stage that waits where ``_check_project_name_sync`` did not."""
    yield from _project_answer_steps()
    error = _project_unanswered()
    if error:
        raise StageAbort(error)


def _check_uuid_consistency(context) -> str:
    """Check that every assigned object's record carries a UUID.

    Returns an error message string, or empty string if all OK.
    """
    missing_uuid = []
    gone = []  # no UUID, and no object of that name for a migration to find
    for group in iterate_active_object_groups(context.scene):
        for assigned in group.assigned_objects:
            # Read off the record, ahead of any lookup: resolving a record
            # with no UUID raises.
            if assigned.included and not assigned.uuid:
                if assigned.name and bpy.data.objects.get(assigned.name):
                    missing_uuid.append(assigned.name)
                else:
                    gone.append(assigned.name or "?")
    if gone:
        names = ", ".join(gone[:3])
        more = iface_(" (+{count} more)").format(count=len(gone) - 3) if len(gone) > 3 else ""
        return iface_("Group members with no UUID and no object in this file: {names}{more}. Remove them from their groups.").format(names=names, more=more)
    if missing_uuid:
        names = ", ".join(missing_uuid[:3])
        more = iface_(" (+{count} more)").format(count=len(missing_uuid) - 3) if len(missing_uuid) > 3 else ""
        return iface_("Objects missing UUID: {names}{more}. Run UUID Migration first.").format(names=names, more=more)
    # Check if broader migration is needed (pins, pairs, keyframes)
    from ..core.compat.scene_identifiers import needs_migration
    return needs_migration()


def _check_merge_pairs_stitch(context) -> str:
    """Reject a transfer when any merge pair's stitch cannot reach the solver.

    Asks ``merge_pair_problem``, the same function the encoder refuses with,
    so the check and the encode cannot disagree about a pair. Returns an
    error message naming each such pair and its reason, or an empty string.
    Nothing is written to a pair: a stale one is reported, not cleared.
    """
    from ..mesh_ops.merge_ops import _member_types, merge_pair_problem, pair_label

    scene = context.scene
    state = get_addon_data(scene).state
    members = _member_types(scene)
    problems = []
    for pair in state.merge_pairs:
        problem = merge_pair_problem(scene, pair, members)
        if problem is not None:
            problems.append(f"{pair_label(pair)}: {problem}")
    if not problems:
        from ..mesh_ops.tack_ops import first_problem

        return first_problem(scene)
    more = (
        iface_(" (+{count} more)").format(count=len(problems) - 3)
        if len(problems) > 3 else ""
    )
    return iface_(
        "Merge pair(s) that cannot stitch: {problems}{more}. Fix each under "
        "Merge Pairs before transferring."
    ).format(problems="; ".join(problems[:3]), more=more)


def report_build_outcome(op) -> None:
    """Report a finished build's outcome through ``op.report``.

    Every operator that starts a remote build finishes as soon as the
    status leaves ``BUILDING``, and a failed build leaves it exactly as a
    successful one does, so the outcome is read here before anything is
    reported about it. This is the single reporting path for all of them,
    so the status test, the headline extraction and the wording are
    defined once and cannot differ from one build button to the next.

    ``com.server_error`` carries the build worker's headline on its first
    line and its traceback below it. The two surfaces this reaches, the
    operator status bar and the panel label, each render a single line,
    so only the headline is reported and the traceback stays in the
    Console panel.

    Success is claimed only for the statuses that mean the scene is built
    and runnable. Leaving ``BUILDING`` does not imply that on its own: a
    lost connection, a stopped server and a protocol mismatch all leave
    it too, and each ends the build with no scene to run. Those report
    the status they landed on, so the message never claims more than the
    status supports.
    """
    status = com.info.status
    if status == RemoteStatus.SIMULATION_FAILED:
        headline = com.server_error.partition("\n")[0]
        op.report(
            {"ERROR"},
            iface_("Build failed: {error}").format(error=headline),
        )
    elif status in (RemoteStatus.READY, RemoteStatus.RESUMABLE):
        # [feature] msg:report_build_outcome.build_completed_successfully
        op.report({"INFO"}, iface_("Build completed successfully."))
    else:
        # [feature] msg:report_build_outcome.build_ended_without_a_result
        op.report(
            {"WARNING"},
            iface_("Build ended without a result: {status}").format(
                status=status.value
            ),
        )


def report_build_outcome_if_landed(op) -> None:
    """``report_build_outcome`` for an operator whose upload may have been
    given up: an Abort of the upload ends the wait with the status the server
    held before (READY from an earlier build), which read as a build that
    just finished. Reported only when this operator's upload landed.

    The landing is noted in ``op._landed`` (an Event), never on the
    operator itself from the report's callback: the report can come after the
    modal ended, when Blender has freed the operator and touching it raises."""
    if not op._landed.is_set():
        # [feature] msg:report_build_outcome_if_landed.canceled_before_the_scene_was_uploaded
        op.report({"INFO"}, iface_("Canceled before the scene was uploaded."))
        return
    report_build_outcome(op)


class TransferRequestMixin:
    """Shared request methods for transfer operators.

    Data and param ship together through a single ``upload_atomic``
    transaction so the server cannot observe a mismatched (data, param)
    pair mid-build. Upload sites call ``core.encoder.prepare_upload`` for
    ``(data, param, data_hash, param_hash)`` (which also stamps the local
    cache), then dispatch via ``com.build_pipeline`` or ``com.upload_only``.
    """

    def request_delete(self):
        self._mode = "delete"
        return com.query(_DELETE_QUERY, _DELETE_MESSAGE)


def _draw_passes(layout, context, state) -> None:
    """The Multi-Pass Cloth box. Its title says so while it is in effect, as it
    is closed at first."""
    from ..mesh_ops import refine_ops

    box = layout.box()
    row = box.row(align=True)
    row.alignment = 'LEFT'
    row.prop(state, "show_passes", icon="TRIA_DOWN" if state.show_passes else "TRIA_RIGHT", emboss=False, text="")
    title = iface_("Multi-Pass Cloth ({count} Passes)").format(count=state.run_passes) \
        if state.run_passes > 1 else iface_("Multi-Pass Cloth")
    row.label(text=title, icon="MOD_CLOTH")
    if not state.show_passes:
        return
    box.prop(state, "run_passes")
    shells = refine_ops.drawn_shells(context.scene)
    if not shells:
        _draw_wrapped(box, context, iface_("More than one pass needs cloth. Add an object to a Shell group"), "INFO")
    elif state.run_passes > 1:
        col = box.column(align=True)
        col.label(text="Refine in Passes")
        # The scene's own list, of which the rows show the shells.
        col.template_list("SOLVER_UL_RefineObjects", "", context.scene, "objects",
                          state, "refine_objects_index", rows=min(max(len(shells), 2), 6))
        shells = refine_ops.drawn_wanted(context.scene)
        if not shells:
            _draw_wrapped(box, context,
                          iface_("More than one pass needs cloth to refine. Turn it on in the list of the Multi-Pass Cloth box"), "INFO")
            return
        col = box.column(align=True)
        col.prop(state, "run_max_increase")
        col.label(text=iface_("{before} to {after} triangles").format(
            before=f"{refine_ops.coarse_triangles(shells):,}",
            after=f"{refine_ops.allowed(shells, state.run_max_increase):,}"))


def _draw_run(box, context, state) -> None:
    """Run, with the passes it makes, and the way back from a refined mesh."""
    from ..mesh_ops import refine_ops
    from ..nodes import passes

    _draw_passes(box, context, state)
    many = state.run_passes > 1
    row = box.row()
    if many:
        row.operator("object.run_shell_passes", icon="PLAY",
                     text=iface_("Run {count} Passes").format(count=state.run_passes))
    else:
        # Several passes start with a Transfer, so only this run can be of an
        # older scene.
        changed = SOLVER_OT_Run.poll(context) and changed_objects(context.scene)
        row.operator(SOLVER_OT_Run.bl_idname, icon="ERROR" if changed else "PLAY")
    row.operator(SOLVER_OT_ResumeFrom.bl_idname, icon="PREV_KEYFRAME").staged = True
    now = passes.status()
    if now["state"] == "FAILED":
        _draw_wrapped(box, context, now["message"], "ERROR")
    if now["state"] != "RUNNING" and refine_ops.held(context.scene):
        # [feature] hint:_draw_run.refined_mesh_temporary_until_baked
        draw_hint(
            box, context, iface_("Refined mesh, temporary until baked"), icon="MOD_TRIANGULATE", depth=2)
        box.operator("object.restore_original_meshes", icon="LOOP_BACK")


def _draw_wrapped(layout, context, text, icon) -> None:
    """*text* over as many lines as the sidebar needs for it."""
    import textwrap

    width = context.region.width / ui_scale(context)
    col = layout.column(align=True)
    for k, line in enumerate(textwrap.wrap(text, max(16, int((width - 70) / 6.5)))):
        col.label(text=line, icon=icon if k == 0 else "BLANK1", translate=False)


# [feature] panel:SSH_PT_SolverPanel
class SOLVER_PT_SolverPanel(Panel):
    bl_label = "Solver"
    bl_idname = "SSH_PT_SolverPanel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = get_category_name()

    @classmethod
    def poll(cls, context):
        return has_addon_data(context.scene)

    @with_object_index
    def draw(self, context):
        root = get_addon_data(context.scene)
        state = root.state
        layout = self.layout
        has_dynamic = has_simulatable_dynamics(context.scene)
        box = layout.box()
        # Every button in this box encodes the scene with cbor2, so an install
        # whose bundled wheel never landed can do nothing here. Saying so on
        # THIS panel is what makes the condition findable: the recovery button
        # lives on the Backend Communicator panel, which a user who only wants
        # to press Transfer has no reason to open, and without this line their
        # first sign of trouble is a failure from a button that looked ready.
        if not cbor2_available():
            row = box.row()
            draw_wrapped(
                row, context, iface_("cbor2 is missing; Transfer and Run cannot encode"), icon="ERROR", depth=2)
            row = box.row()
            draw_wrapped(
                row, context, iface_("Install it from the Backend Communicator panel"), depth=2)
        row = box.row()
        row.operator(SOLVER_OT_Transfer.bl_idname, icon="EXPORT")
        row.operator(SOLVER_OT_UpdateParams.bl_idname, icon="OPTIONS")
        row = box.row()
        row.operator(SOLVER_OT_CheckStartPose.bl_idname, icon="VIEWZOOM")
        _draw_run(box, context, state)

        row = box.row()
        row.operator(SOLVER_OT_FetchData.bl_idname, icon="IMPORT")
        row.operator(SOLVER_OT_DeleteRemoteData.bl_idname, icon="TRASH")

        row = box.row()
        row.operator("solver.bake_all_animation", icon="ACTION")
        row.operator("solver.bake_all_single_frame", icon="KEYFRAME")

        row = box.row()
        row.operator(SOLVER_OT_ClearAnimation.bl_idname, icon="OBJECT_ORIGIN")

        # Surface missing PC2 files so the user can copy data/<basename>/
        # into place after a rename/duplicate. File-level check (not dir)
        # because an empty data/ directory can still exist.
        try:
            missing_pc2 = _find_missing_pc2_paths(context)
        except OSError as exc:
            # Draw cannot raise: the cause is shown here and written once.
            from ..models.console import console
            console.write_once(f"cannot list the PC2 data directory: {exc}")
            draw_wrapped(
                box.row(), context, iface_("Cannot list the data folder: {error}").format(error=exc), icon="ERROR", depth=2)
            missing_pc2 = []
        if missing_pc2:
            row = box.row()
            row.label(
                text=iface_("Data path: {path} does not exist.").format(path=missing_pc2[0]),
                icon="ERROR",
            )
            mismatch = _detect_pc2_basename_mismatch(context)
            if mismatch:
                old_name, new_name = mismatch
                row = box.row()
                row.operator(
                    SOLVER_OT_MigratePC2Folder.bl_idname,
                    icon="FILE_REFRESH",
                    text=iface_("Migrate data/{old_name}/ \u2192 data/{new_name}/").format(old_name=old_name, new_name=new_name),
                )
            list_box = box.box()
            list_box.label(text=iface_("Missing files ({count}):").format(count=len(missing_pc2)))
            col = list_box.column(align=True)
            for path in missing_pc2:
                col.label(text=path)

        # A cache modifier on an object no group claims. Every gate above
        # ignores it on purpose, so name it here: otherwise it is an
        # addon-created modifier, usually with a filepath that resolves to
        # nothing, that the addon will neither act on nor admit exists.
        orphans = find_orphan_solver_caches()
        if orphans:
            names = ", ".join(repr(obj.name) for obj in orphans[:3])
            if len(orphans) > 3:
                names = join("", [
                    names, iface_(", +{count} more").format(count=len(orphans) - 3)])
            col = box.column(align=True)
            draw_wrapped(
                col, context, iface_("Stale cache on {names}").format(names=names), icon="ERROR", depth=2)
            col.label(text=iface_("(not in any group)"))
            col.operator(SOLVER_OT_RemoveStaleCaches.bl_idname, icon="TRASH")

        if is_bake_running():
            done, total, status, _ = bake_progress_snapshot()
            _draw_progress(
                box, done, total, status or "Baking...", "TIME", "solver.bake_abort"
            )

        if is_capture_running():
            done, total, status, _ = capture_progress_snapshot()
            _draw_progress(
                box,
                done,
                total,
                status or "Capturing...",
                "REC",
                "solver.capture_abort",
            )

        if is_pin_capture_running():
            done, total, status, _ = pin_capture_progress_snapshot()
            _draw_progress(
                box,
                done,
                total,
                status or "Capturing pin...",
                "REC",
                "solver.pin_capture_abort",
            )

        # Show missing frames warning (not during simulation)
        if holds_foreign_upload(state):
            _draw_wrapped(box, context, iface_(
                "The server holds an earlier upload of project '{name}'. This "
                "file has not transferred it, so its statistics are not shown."
            ).format(name=com.project_name), "INFO")
        elif (upload_mismatch(state) and not com.busy()
              and com.info.status in (RemoteStatus.READY, RemoteStatus.RESUMABLE,
                                      RemoteStatus.SIMULATION_FAILED)):
            _draw_wrapped(box, context, iface_(
                "The server holds another upload of project '{name}' than "
                "this file last recorded."
            ).format(name=com.project_name), "INFO")
        n_missing = (0 if holds_foreign_upload(state)
                     else unfetched_frame_count(context.scene))
        if n_missing > 0:
            draw_wrapped(
                box, context,
                iface_("1 frame unfetched. Press \"Fetch All Animation\".") if n_missing == 1
                else iface_("{count} frames unfetched. Press \"Fetch All Animation\".").format(count=n_missing),
                icon="ERROR",
            )
        n_offline = offline_unfetched_frame_count(context.scene)
        if n_offline > 0:
            draw_wrapped(
                box, context,
                iface_("Solved frames never fetched: {count}. Start the server "
                       "and press \"Fetch All Animation\".").format(count=n_offline),
                icon="ERROR",
            )

        if not has_dynamic:
            # [feature] hint:SOLVER_PT_SolverPanel.no_dynamics_to_simulate
            layout.label(text="No dynamics to simulate", icon="ERROR")

        if com.info.status == RemoteStatus.WAITING_FOR_DATA and has_dynamic and state.run_passes == 1 and SOLVER_OT_Transfer.poll(context):
            row = box.row()
            # [feature] hint:SOLVER_PT_SolverPanel.click_transfer_to_upload_data
            row.label(text="Click \"Transfer\" to upload data", icon="INFO")

        # Warn when local animation is the only blocker for Run
        from ..mesh_ops.refine_ops import held
        if local_animation_blocks_run(context) and not (state.run_passes > 1 and held(context.scene)):
            if _server_can_run(context):
                row = box.row()
                # [feature] hint:SOLVER_PT_SolverPanel.clear_local_animation_before_running
                draw_hint(
                    row, context, iface_("Clear local animation before running"), icon="INFO", depth=2)

        # Deformation caches: batch re-capture / clear of every STATIC-collider
        # deform cache and every animated-pin capture. Plain (always-expanded)
        # box so both actions are always visible; each button's poll() greys it
        # out when there is nothing to capture / clear.
        box = layout.box()
        box.label(text="Deformations", icon="MOD_SIMPLEDEFORM")
        box.operator(
            SOLVER_OT_RecaptureAllDeformations.bl_idname, icon="FILE_REFRESH"
        )
        box.operator(SOLVER_OT_ClearAllDeformations.bl_idname, icon="TRASH")

        # Export the simulated mesh sequence to a USD / Alembic cache: a
        # lighter alternative to the shape-key bake for long/heavy animations.
        # Each button's poll() greys it out when there is nothing to export
        # (no simulated mesh in the view layer, or a solver activity in flight).
        box = layout.box()
        box.label(text="Export", icon="EXPORT")
        row = box.row()
        row.operator("solver.export_usd", icon="EXPORT")
        row.operator("solver.export_alembic", icon="EXPORT")

        # JupyterLab expandable box
        box = layout.box()
        row = box.row(align=True)
        row.alignment = 'LEFT'
        row.prop(state, "show_jupyter", icon="TRIA_DOWN" if state.show_jupyter else "TRIA_RIGHT", emboss=False, text="")
        row.label(text="JupyterLab", icon="FILE_SCRIPT")
        if state.show_jupyter:
            if not com.is_connected():
                # [feature] hint:SOLVER_PT_SolverPanel.connect_to_server_to_export_delete
                box.label(text="Connect to server to export/delete", icon="INFO")
            row = box.row(align=True)
            row.operator("solver.jupyter_export", icon="EXPORT")
            row.operator("solver.jupyter_open", icon="URL")
            row.operator("solver.jupyter_delete", icon="TRASH")
            row = box.row(align=True)
            row.operator("debug.transfer_without_build", icon="ARROW_LEFTRIGHT", text="Transfer without Build")
            row.operator("debug.build", icon="MOD_BUILD")
            row = box.row()
            row.prop(state, "jupyter_port", text="Port")

        # MCP Server section
        from ..mcp.mcp_server import get_mcp_server, is_mcp_running
        box = layout.box()
        row = box.row(align=True)
        row.alignment = 'LEFT'
        row.prop(
            state, "show_mcp",
            icon="TRIA_DOWN" if state.show_mcp else "TRIA_RIGHT",
            emboss=False, text="",
        )
        # The port the server listens on. The Port field is this scene's setting,
        # which a file load or a scene switch changes under a running server.
        mcp_label = iface_("MCP Server (Running :{port})").format(port=get_mcp_server().port) if is_mcp_running() else "MCP Server (Stopped)"
        row.label(text=mcp_label, icon="NETWORK_DRIVE")
        if state.show_mcp:
            from .mcp_ops import MCP_OT_StartServer, MCP_OT_StopServer
            row = box.row(align=True)
            mcp_running = is_mcp_running()
            if mcp_running:
                row.operator(MCP_OT_StopServer.bl_idname, icon="PAUSE")
            else:
                row.operator(MCP_OT_StartServer.bl_idname, icon="PLAY")
            sub = row.row()
            sub.enabled = not mcp_running
            sub.prop(state, "mcp_port", text="Port")


# [node] action.abort_operation
# [feature] op:solver.encode_cancel
@refuse_when_unavailable
class SOLVER_OT_EncodeCancel(Operator):
    """Stop preparing the scene; nothing is sent"""

    bl_idname = "solver.encode_cancel"
    bl_label = "Cancel"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, _):
        return encode_progress.is_active()

    def execute(self, context):
        from ..nodes import passes

        encode_progress.request_cancel()
        passes.abandon()
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] none: selects in the viewport
# [feature] op:solver.select_squeezed
class SOLVER_OT_SelectSqueezed(Operator):
    """Select the squeezed patch in its mesh"""

    bl_idname = "solver.select_squeezed"
    bl_label = "Select Squeezed Patch"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:SOLVER_OT_SelectSqueezed.index
    index: IntProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        found = start_marks.squeezed()
        if self.index >= len(found):
            return {"CANCELLED"}
        name, _percent, vertices = found[self.index]
        return _select_found(self, context, [(name, vertices)])


# [node] none: selects in the viewport
# [feature] op:solver.select_start_finding
class SOLVER_OT_SelectStartFinding(Operator):
    """Select the stitches that cannot be welded or closed, or the piece sewn to nothing"""

    bl_idname = "solver.select_start_finding"
    bl_label = "Select What Was Found"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:SOLVER_OT_SelectStartFinding.index
    index: IntProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        found = start_marks.picks()
        if self.index >= len(found):
            return {"CANCELLED"}
        return _select_found(self, context, found[self.index][2])


def _select_found(operator, context, wanted):
    """Select each ``(object name, vertices)`` of *wanted* and show the
    vertices in Edit Mode; with no vertices, the objects alone."""
    import numpy as np

    from ..core.numpy_mesh_utils import edge_vertex_indices, loop_vertex_indices

    objects = []
    for name, _vertices in wanted:
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "MESH" or not obj.visible_get():
            # [feature] msg:_select_found.is_not_a_mesh_in_view
            told(operator).report({"ERROR"}, iface_("'{name}' is not a mesh in view").format(name=name))
            return {"CANCELLED"}
        objects.append(obj)
    if selection.mode(context) != "OBJECT":
        selection.set_mode("OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    context.view_layer.objects.active = objects[0]
    if wanted[0][1] is None:
        return {"FINISHED"}
    for obj, (_name, vertices) in zip(objects, wanted):
        # Whole arrays: a Python step per vertex, edge and face took a second
        # on a mesh of 160,000 vertices.
        mesh = obj.data
        wanted_ids = np.asarray(list(vertices), dtype=np.int64)
        chosen = np.zeros(len(mesh.vertices), dtype=bool)
        chosen[wanted_ids[(wanted_ids >= 0) & (wanted_ids < len(chosen))]] = True
        mesh.vertices.foreach_set("select", chosen)
        mesh.edges.foreach_set("select", chosen[edge_vertex_indices(mesh)].all(axis=1))
        starts = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_start", starts)
        corners = chosen[loop_vertex_indices(mesh)]
        mesh.polygons.foreach_set(
            "select", np.logical_and.reduceat(corners, starts) if len(starts) else starts.astype(bool))
    context.tool_settings.mesh_select_mode = (True, False, False)
    selection.set_mode("EDIT")
    return {"FINISHED"}


# [node] action.check_start_pose
# [feature] op:solver.check_start_pose
@refuse_when_unavailable
class SOLVER_OT_CheckStartPose(SteppedOperator, Operator):
    """Look for crossing triangles, triangles closer than their contact
    offsets and triangles past the Strain Limit, without sending anything"""

    bl_idname = "solver.check_start_pose"
    bl_label = "Check Start Pose"

    @classmethod
    def poll(cls, _):
        from ..mesh_ops.snap_ops import snap_refusal

        refusal = snap_refusal()
        if refusal:
            cls.poll_message_set(refusal)
        return not refusal

    def steps(self, context, job):
        from ..core import start_check, start_marks

        try:
            report = yield from start_check.check_start_pose_steps(context, job)
        except ValueError as exc:
            if not self._from_ui:
                start_check.last_error = exc
            told(self).report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        except Exception as exc:
            if not self._from_ui:
                start_check.last_error = exc
            raise
        start_check.last_report = report
        if self._from_ui:
            for kind in ("crossing", "too_close", "off_pattern", "over_strain", "squeezed", "refused",
                         "blocked", "in_the_way"):
                for row in report[kind]:
                    print(f"start pose {kind}: {row}")
            start_marks.bring_into_view(context)
        told(self).report({"INFO"} if report["clean"] else {"WARNING"}, start_check.summary(report))
        return {"FINISHED"}


# Why the buttons that act on the server's run are greyed in a scene that has
# nothing to do with it.
_NOTHING_OF_THIS_FILE = "Nothing of this file has been transferred. Add a group, then Transfer"


class PanelHint(str):
    """A poll message that tells an artist which button comes next. The MCP
    tools leave it out: ``poll_cause`` names the same causes by their tools."""


def _say_what_is_missing(cls, context, *, transferred: bool) -> None:
    """The tooltip of a greyed Transfer or Run: the one thing to do next, the
    connection first. *transferred* asks for the scene to be on
    the server too. It only words what the poll has decided."""
    status = com.info.status
    if not com.is_connected():
        text = iface_("Connect first: Backend Communicator, Connect")
    elif not com.is_server_running():
        text = iface_("Start the server first: Backend Communicator, Start Server")
    elif not has_simulatable_dynamics(context.scene):
        text = iface_("Put a mesh in a group first: Cloth in the Tailor panel, or Create Group")
    elif status.in_progress() or com.busy() or _staged_encode_active() or is_running(com.info.response):
        text = iface_("Wait until the present work has ended")
    elif transferred and local_animation_blocks_run(context):
        text = iface_("Press Clear Local Animation first")
    elif transferred:
        text = iface_("Press Transfer first")
    else:
        text = iface_(status.value)
    cls.poll_message_set(PanelHint(text))


# [node] action.transfer_data
# [feature] op:solver.transfer
@refuse_when_unavailable
class SOLVER_OT_Transfer(AsyncOperator):
    """Upload the scene to the solver. What the server has already built for
    it is reused where it can be; Delete Remote Data wipes everything."""

    bl_idname = "solver.transfer"
    bl_label = "Transfer"

    # [feature] prop:SOLVER_OT_Transfer.at_once
    at_once: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    _mode = None
    timeout: float = 300.0
    auto_redraw: bool = True

    @classmethod
    def poll(cls, context):
        refusal = scene_job_refusal()
        if refusal:
            cls.poll_message_set(refusal)
            return False
        response = com.info.response
        has_dynamic = has_simulatable_dynamics(context.scene)
        # ``status.ready()`` is a protocol-version check only; it
        # returns True for every active operation (BUILDING, FETCHING,
        # STARTING_SOLVER, ...). ``status.in_progress()`` is the
        # explicit "server is doing something the user shouldn't
        # interrupt" set. ``not is_running(response)`` only inspects
        # the cached server response, which lags by one PollTick after
        # a click, so STARTING_SOLVER right after Run would otherwise
        # let Transfer stay clickable for a window.
        ready = (
            has_dynamic
            and not com.busy()
            and not _staged_encode_active()
            and com.is_connected()
            and com.is_server_running()
            and com.info.status.ready()
            and not com.info.status.in_progress()
            and not is_running(response)
            # The server busy with another project answers no status, and
            # refuses the upload after the whole scene was encoded for it.
            and not com.busy_project
            and com.connection.remote_root
        )
        if not ready:
            _say_what_is_missing(cls, context, transferred=False)
        return ready

    def execute(self, context):
        _say_wind(self, context)
        _say_sand(self, context)
        _say_inflation(self, context)
        error = _check_project_name_sync(context, wait=self.at_once)
        if error:
            self.report({"ERROR"}, error)
            return {"CANCELLED"}
        error = _check_uuid_consistency(context)
        if error:
            self.report({"ERROR"}, error)
            return {"CANCELLED"}
        error = _check_merge_pairs_stitch(context)
        if error:
            self.report({"ERROR"}, error)
            return {"CANCELLED"}
        # Transfer is upload-only: it overwrites data.pickle and
        # param.pickle atomically and lets the server's build pipeline
        # decide what cached artifacts (tetrahedralization, BVH, mesh
        # caches) remain valid for the new payload. To wipe everything,
        # the user has a dedicated "Delete Remote Data" button.
        #
        # The scene encode runs on the main thread and can take seconds on
        # heavy scenes, so split it across staged modal ticks: the panel
        # shows a labeled progress bar from the moment of the click instead
        # of a frozen cursor, and the geometry / parameter / upload phases
        # are each named as they run. See AsyncOperator.start_stages.
        self._mode = "pipeline"
        self._payload = {}
        waits = [] if self.at_once else [
            ("Waiting for the server...", _stage_project_answer)]
        return self.start_stages(context, waits + [
            ("Encoding scene geometry...", self._stage_encode_geometry,
             _geometry_units(context)),
            ("Encoding parameters...", self._stage_encode_params, _PARAM_UNITS),
            ("Uploading scene...", self._stage_upload),
        ], at_once=self.at_once)

    def _stage_encode_geometry(self, context):
        try:
            data, data_hash = yield from encode_obj_steps(context)
        except (Cbor2NotInstalledError, ValueError) as e:
            com.set_error(str(e))
            # A degenerate tessellation is the one refusal that both costs the
            # artist a Transfer and has a one-click repair, so it gets a dialog
            # carrying that repair rather than a status-bar line they have to
            # read sideways. Every other error keeps the reported line alone.
            popup_transfer_error(e)
            raise StageAbort(str(e))
        self._payload["data"] = data
        self._payload["data_hash"] = data_hash

    def _stage_encode_params(self, context):
        from ..core.force_field import upload_refusal

        try:
            param, param_hash = yield from encode_param_steps(context)
        except (Cbor2NotInstalledError, ValueError) as e:
            com.set_error(str(e))
            raise StageAbort(str(e))
        self._payload["param"] = param
        self._payload["param_hash"] = param_hash
        _report_fluid_volumes(self)
        # Both payloads are known here, before anything is sent: the server
        # refuses an upload whose two payloads together pass what a transfer
        # carries without reading it, which a streamed connection would see
        # as a reset socket rather than this reason.
        why = upload_refusal(len(self._payload["data"]), len(param))
        if why is not None:
            com.set_error(why)
            raise StageAbort(why)

    def _stage_upload(self, context):
        # The topology stamp and the objects' transferred world matrices land
        # when the upload has reached the server, not in the encoder and not
        # when the add-on accepts the request: a scene that never reached the
        # server is not recorded as transferred, so its stale-topology
        # warning still fires. Something can change between the click and
        # this last stage (the connection drops, the server takes up another
        # project's work, a run starts outside), and the request is then
        # refused; and the server can still refuse the upload itself (it is
        # building, or busy with another project), or the transport can lose
        # it. The scene's fetched animation map is keyed by the previous
        # upload's data, and drops with the record. An upload the server took
        # is recorded when its report comes even if an Abort gave the request
        # up meanwhile, with the stamp this Transfer encoded.
        scene = context.scene
        stamp = get_addon_data(scene).state.pending_transfer_stamp()

        landed = self._landed = threading.Event()

        project = com.project_name
        data_hash = self._payload["data_hash"]
        param_hash = self._payload["param_hash"]

        def record_landed_upload():
            landed.set()
            state = get_addon_data(scene).state
            state.commit_transfer(stamp)
            state.record_sent_upload(project, data_hash, param_hash)
            com.animation.clear()

        if not com.build_pipeline(
            data=self._payload["data"], param=self._payload["param"],
            data_hash=self._payload["data_hash"],
            param_hash=self._payload["param_hash"],
            message="Uploading scene...",
            on_landed=record_landed_upload,
        ):
            # What is in the way, in the words the panel shows it.
            raise StageAbort(iface_(com.info.status.value))

    def is_complete(self) -> bool:
        if self._mode != "pipeline":
            return False
        if com.busy():
            return False
        return com.info.status != RemoteStatus.BUILDING

    def is_cancelled(self) -> bool:
        return com.is_aborting()

    def on_complete(self, context):
        from ..models.console import console as _console
        _console.write(f"[Transfer] complete: {com.info.status.value}")
        report_build_outcome_if_landed(self)


# [node] action.run_simulation
# [feature] op:solver.run
@refuse_when_unavailable
class SOLVER_OT_Run(AsyncOperator):
    """Run the solver."""

    bl_idname = "solver.run"
    bl_label = "Run"
    cancel_message = "Canceled before the run was started."

    @classmethod
    def description(cls, context, _properties):
        changed = changed_objects(context.scene) if has_addon_data(context.scene) else []
        if not changed:
            return tip_("Run the solver.")
        return tip_("'{object}' has changed since the last Transfer. Transfer first").format(object=changed[0])

    # [feature] prop:SOLVER_OT_Run.at_once
    at_once: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    timeout: float = 86400.0  # 24 hours for long simulations
    auto_redraw: bool = True

    @classmethod
    def poll(cls, context):
        if not _poll_passes(cls, "run_simulation") or not _poll_frame_delivery(cls):
            return False
        if is_bake_running():
            return False
        base = (
            _server_can_run(context)
            and not local_animation_blocks_run(context)
        )
        if not base:
            _say_what_is_missing(cls, context, transferred=True)
        return base

    def execute(self, context):
        _say_wind(self, context)
        _say_sand(self, context)
        _say_inflation(self, context)
        from ..nodes import passes

        passes.forget_ended()
        error = _check_project_name_sync(context, wait=self.at_once)
        if error:
            self.report({"ERROR"}, error)
            return {"CANCELLED"}
        # The click-time drift check re-encodes the scene (compute_data_hash),
        # which is the same heavy main-thread work as Transfer, so stage it
        # behind a labeled progress bar instead of freezing on the click. The
        # final stage starts the solver; after it the modal waits on the sim.
        waits = [] if self.at_once else [
            ("Waiting for the server...", _stage_project_answer)]
        return self.start_stages(context, waits + [
            ("Checking scene geometry...", self._stage_check_geometry,
             _geometry_units(context)),
            ("Checking parameters...", self._stage_check_params, _PARAM_UNITS),
            ("Starting solver...", self._stage_start_run),
        ], at_once=self.at_once)

    def _stage_check_geometry(self, context):
        # Refuse the run when the live encoded data no longer matches what
        # the server echoed on its last status response. ``poll`` deliberately
        # ignores hashes so the button is always actionable; the user lands
        # here when their geometry edits haven't been pushed yet.
        yield from _warn_if_mesh_topology_stale_steps(self, context)
        try:
            local_data = yield from data_hash_steps(context)
        except (Cbor2NotInstalledError, ValueError) as e:
            # The panel's repair branch reads `com.error`, so a dialog the
            # artist dismisses would otherwise take the repair with it.
            com.set_error(str(e))
            popup_transfer_error(e)
            raise StageAbort(str(e))
        from ..core.facade import engine
        server_data = engine.state.server_data_hash
        if server_data and local_data != server_data:
            if holds_foreign_upload(get_addon_data(context.scene).state):
                raise StageAbort(iface_(
                    "This file has not transferred what the server holds. "
                    "Click \"Transfer\" before running."))
            raise StageAbort(
                iface_(
                    "Geometry has changed since the last transfer. "
                    "Click \"Transfer\" to re-upload before running."
                )
            )

    def _stage_check_params(self, context):
        try:
            local_param = yield from param_hash_steps(context)
        except (Cbor2NotInstalledError, ValueError) as e:
            # Same treatment as the geometry check above: a refusal here is
            # the artist's to act on, so it sets the panel error rather than
            # reaching the generic encode-failure fallback.
            com.set_error(str(e))
            raise StageAbort(str(e))
        from ..core.facade import engine
        server_param = engine.state.server_param_hash
        if server_param and local_param != server_param:
            raise StageAbort(
                iface_(
                    "Parameters have changed since the last transfer. "
                    "Click \"Update Params\" before running."
                )
            )
        # Both checks passed: what the server holds is this scene's.
        _adopt_server_upload(context)

    def _stage_start_run(self, context):
        # The scene's animation is cleared only once the run is taken up.
        # Something can start between the click and this last stage (a Fetch
        # All from a script or the MCP server, or one queued ahead of the
        # run): the run is then refused, and clearing first deleted the
        # animation that fetch was applying and its record of applied frames,
        # for a run that never started. Nothing of the accepted run reaches
        # the scene before this stage returns: its frames are applied by the
        # frame pump on later ticks.
        #
        # Accepted is not yet started: the server can still refuse the start,
        # or answer busy with another project, and that answer arrives on a
        # later tick. So the visible shape is captured here, where it was
        # always taken, and the animation is cleared and the shape keyed as
        # frame 1 only once the start settles and is not turned down. Every
        # Run route (MCP run_simulation, the scripting API) runs this stage.
        if context.screen and context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
        scene = context.scene
        # Captured BEFORE the request: the start can be settled within the
        # tick that takes the Run up, which calls the hook inside com.run.
        # Captured after, that hook cleared the animation and keyed nothing.
        snapshots = capture_animation_targets(context)

        def clear_for_taken_up_run():
            with bpy.context.temp_override(scene=scene):
                apply_animation_targets(
                    bpy.context, snapshots, clear_existing=True)

        if not com.run(context, on_taken_up=clear_for_taken_up_run):
            # What is in the way, in the words the panel shows it.
            raise StageAbort(iface_(com.info.status.value))

    def is_complete(self) -> bool:
        status = com.info.status
        return status not in (
            RemoteStatus.SIMULATION_IN_PROGRESS,
            RemoteStatus.LOADING_SOLVER,
            RemoteStatus.STARTING_SOLVER,
        )


def _server_can_run(context) -> bool:
    """Whether the server side lets Run start, a local animation aside: the
    part of Run's poll that the panel's "Clear local animation" note shares."""
    status = com.info.status
    response = com.info.response
    return (
        not com.busy()
        and not _staged_encode_active()
        and status in (
            RemoteStatus.READY,
            RemoteStatus.RESUMABLE,
            RemoteStatus.SIMULATION_FAILED,
        )
        and com.is_connected()
        and com.is_server_running()
        and status.ready()
        and not is_running(response)
        # A refused build reads as a failed simulation here, and the
        # server has nothing built to start.
        and response.get("status") != "NO_BUILD"
        # A file that holds objects but no record of its Transfer (saved
        # before it, then reopened) may hold exactly what was sent: the click's
        # geometry check decides that.
        and not foreign_upload_and_no_objects(context.scene)
    )


def past_last_frame_warning(context, checkpoint: int) -> str:
    """What a resume from the solver's saved state *checkpoint* is warned
    with when no frame is left after it, or "". The solver loads it, simulates
    nothing and reports a finished run. Not a refusal: a script or node graph
    that resumes a finished run keeps working."""
    state = get_addon_data(context.scene).state
    if checkpoint < int(state.frame_count) - 1:
        return ""
    return iface_(
        "Frame {frame} is the last frame, so no frame is left to simulate. "
        "Raise Frame Count and press Update Params to simulate further."
    ).format(frame=checkpoint_to_blender_frame(
        checkpoint, resolve_start_frame(state)))


def _refuse_drifted_resume(op, context) -> bool:
    """Switch to the panel's project and refuse a Resume of a drifted scene.

    Returns True, with the reason reported on *op*, when the resume must not
    go ahead. Resume does NOT re-upload or rebuild; it continues the run
    already on the server from a checkpoint (a rebuild happens only on
    "Transfer" or "Update Params"). So, like Run, it is refused when the live
    encoding has drifted from what the server last echoed: a geometry change
    invalidates the saved state entirely (a fresh Transfer + Run is
    required), and a parameter change must be pushed via "Update Params"
    (which preserves the checkpoints) before resuming. Both Resume operators
    run it, the dialog both before its checkpoint picker opens and at its OK.
    """
    error = _check_project_name_sync(context)
    if error:
        op.report({"ERROR"}, error)
        return True
    _warn_if_mesh_topology_stale(op, context)
    # The drift check re-encodes the scene on the main thread (the same
    # heavy work as Transfer). It runs before the checkpoint picker dialog
    # opens, so the panel's encode bar is not reachable from here; drive
    # the cursor's progress indicator instead so the click is not a silent
    # freeze. The parameter encode includes the force fields: a moving
    # field steps the timeline through every solve frame, and a Fluid
    # Flow whose source changed since the last encode is read again at
    # each, so this can take as long as Transfer's own parameter encode.
    wm = context.window_manager
    wm.progress_begin(0.0, 2.0)
    try:
        wm.progress_update(0.0)
        try:
            local_data = compute_data_hash(context)
        except (Cbor2NotInstalledError, ValueError) as e:
            # See `_stage_check_geometry`: the panel's repair branch reads
            # `com.error`.
            com.set_error(str(e))
            popup_transfer_error(e)
            op.report({"ERROR"}, str(e))
            return True
        wm.progress_update(1.0)
        try:
            local_param = compute_param_hash(context)
        except (Cbor2NotInstalledError, ValueError) as e:
            # Same treatment as the geometry refusal above: a parameter
            # refusal is just as actionable and must not surface as a
            # traceback with no panel error behind it.
            com.set_error(str(e))
            popup_transfer_error(e)
            op.report({"ERROR"}, str(e))
            return True
        wm.progress_update(2.0)
    finally:
        wm.progress_end()
    error = _drift_message(local_data, local_param)
    if error:
        op.report({"ERROR"}, error)
        return True
    _adopt_server_upload(context)
    return False


_DRIFTED_GEOMETRY = ("Geometry has changed; resume is not possible. Click "
                     "\"Transfer\" and \"Run\" for a fresh simulation.")
_DRIFTED_PARAMS = ("Parameters have changed since the last transfer. Click "
                   "\"Update Params\" before resuming.")


def _drift_message(local_data: str, local_param: str, texts=None) -> str:
    """Why hashes *local_data* and *local_param* of the live scene may not
    resume what the server holds, or "". *texts*, a pair (geometry,
    parameters), words the two refusals in place of the panel's."""
    from ..core.facade import engine
    server_data = engine.state.server_data_hash
    server_param = engine.state.server_param_hash
    if server_data and local_data != server_data:
        return texts[0] if texts else iface_(_DRIFTED_GEOMETRY)
    if server_param and local_param != server_param:
        return texts[1] if texts else iface_(_DRIFTED_PARAMS)
    return ""


def _adopt_server_upload(context) -> None:
    """Record the server's upload as this file's, its encoding having been
    checked against the live scene's."""
    from ..core.facade import engine
    get_addon_data(context.scene).state.record_sent_upload(
        com.project_name, engine.state.server_data_hash,
        engine.state.server_param_hash)


def _other_upload_refusal_steps(context):
    """Why the server's frames are not this scene's to fetch, or "".

    Another copy of the file that uploaded under the same project name left
    its run there, and fetched here, its frames replaced this scene's
    animation with no word of it. The scene is encoded only where the file's
    record names another upload, as Run encodes it: a record older than the
    upload (the file was not saved after its Transfer) over an unchanged
    scene is this file's.
    """
    if not upload_mismatch(get_addon_data(context.scene).state):
        return ""
    try:
        local_data = yield from data_hash_steps(context)
        local_param = yield from param_hash_steps(context)
    except (Cbor2NotInstalledError, ValueError) as e:
        # A scene that does not encode cannot be shown to be what the server
        # holds: refused, with why it does not encode.
        return str(e)
    if not _drift_message(local_data, local_param):
        _adopt_server_upload(context)
        return ""
    return iface_(
        "The server holds another upload of project '{name}' than this file "
        "sent, so its frames were not fetched. Click \"Transfer\" and \"Run\" "
        "to simulate this file."
    ).format(name=com.project_name)


def data_hash_steps(context):
    """``compute_data_hash`` in steps (``steps.drain``)."""
    _, digest = yield from encode_obj_steps(context, persist_topology_hash=False)
    return digest


def param_hash_steps(context):
    """``compute_param_hash`` in steps (``steps.drain``)."""
    _, digest = yield from encode_param_steps(context)
    return digest


def _drift_refusal_steps(op, context):
    """What :func:`_refuse_drifted_resume` asks, for the panel's Resume, a
    slice at a time: why the scene may not be resumed, or "". A topology
    warning is reported on *op*."""
    yield from _warn_if_mesh_topology_stale_steps(op, context)
    # A tool that words the two refusals its own way also takes a scene that
    # does not encode as its reply alone, not as the panel's error and dialog.
    owner = op._stage_owner
    texts = owner.drift_texts if owner is not None else None
    try:
        local_data = yield from data_hash_steps(context)
        local_param = yield from param_hash_steps(context)
    except (Cbor2NotInstalledError, ValueError) as e:
        refusal = str(e)
        if not texts:
            com.set_error(refusal)
            popup_transfer_error(e)
    else:
        refusal = _drift_message(local_data, local_param, texts)
        if not refusal:
            _adopt_server_upload(context)
    if refusal and texts:
        owner.own_refusal = refusal
    return refusal


def _resume_check_stages(op, context):
    """The stages of a Resume's guards."""
    def check(context):
        error = yield from _drift_refusal_steps(op, context)
        if error:
            raise StageAbort(error)

    return [
        ("Waiting for the server...", _stage_project_answer),
        ("Checking scene geometry...", check, _geometry_units(context)),
    ]


# [node] action.resume_simulation
# [feature] op:solver.resume
@refuse_when_unavailable
class SOLVER_OT_Resume(AsyncOperator):
    """Resume the solver."""

    bl_idname = "solver.resume"
    bl_label = "Resume"
    cancel_message = "Canceled before resuming."

    # Run the drift guards a slice per tick: the MCP tool sets it.
    # [feature] prop:SOLVER_OT_Resume.staged
    staged: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    timeout: float = 86400.0  # 24 hours for long simulations
    auto_redraw: bool = True

    @classmethod
    def poll(cls, context):
        if not _poll_passes(cls) or not _poll_frame_delivery(cls) or not _poll_frames_landed(cls):
            return False
        if is_bake_running():
            return False
        status = com.info.status
        response = com.info.response
        if foreign_upload_and_no_objects(context.scene):
            cls.poll_message_set(iface_(_NOTHING_OF_THIS_FILE))
            return False
        # Resume stays available not only in the normal RESUMABLE state but also
        # after a failed simulation, as long as the server still holds at least
        # one saved checkpoint to load from. saved_state_frames() reads the
        # cached status response (no network), so this is cheap for poll().
        return (
            not com.busy()
            and not _staged_encode_active()
            and status in (RemoteStatus.RESUMABLE, RemoteStatus.SIMULATION_FAILED)
            and com.is_connected()
            and com.is_server_running()
            and com.info.status.ready()
            and not is_running(response)
            and len(com.saved_state_frames()) > 0
        )

    def execute(self, context):
        _say_wind(self, context)
        _say_sand(self, context)
        _say_inflation(self, context)
        from ..nodes import passes

        passes.forget_ended()
        if self.staged:
            error = _check_project_name_sync(context, wait=False)
            if error:
                self.report({"ERROR"}, error)
                return {"CANCELLED"}
            return self.start_stages(context, _resume_check_stages(self, context) + [
                ("Starting solver...", self._stage_resume),
            ])
        if _refuse_drifted_resume(self, context):
            return {"CANCELLED"}
        warning = past_last_frame_warning(context, max(com.saved_state_frames()))
        if warning:
            self.report({"WARNING"}, warning)
        if context.screen and context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
        # The poll was asked before the switch to the panel's project, and
        # that project may have nothing to resume: say so rather than report
        # a resume that was never asked of the server.
        if not com.resume(context):
            return not_taken_up(self)
        self.setup_modal(context)
        return {"RUNNING_MODAL"}

    def _stage_resume(self, context):
        warning = past_last_frame_warning(context, max(com.saved_state_frames()))
        if warning:
            self.report({"WARNING"}, warning)
        if context.screen and context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
        if not com.resume(context):
            raise StageAbort(iface_(com.info.status.value))

    def is_cancelled(self) -> bool:
        return self.staged and com.is_aborting()

    def is_complete(self) -> bool:
        status = com.info.status
        return status not in (
            RemoteStatus.SIMULATION_IN_PROGRESS,
            RemoteStatus.LOADING_SOLVER,
            RemoteStatus.STARTING_SOLVER,
        )


def saved_checkpoint_frames(state, saved) -> list[int]:
    """The server's saved checkpoints *saved* (``com.saved_state_frames()``)
    as Blender frames, in the same order.

    The status answer lists them by the solver's frame index; the Resume
    dialog and MCP offer and take them by the Blender frame they saved.
    """
    start = resolve_start_frame(state)
    return [checkpoint_to_blender_frame(n, start) for n in saved]


# Credit: Resuming from an earlier frame was requested by Geetaur (GitHub
# issue #59).
def _open_checkpoint_picker(window):
    """Open Resume's checkpoint dialog over *window*, on the next tick: a
    dialog opened from inside the modal tick that ends its operator runs
    underneath it (``popup_transfer_error``)."""
    def _open():
        with bpy.context.temp_override(window=window):
            # Refused when what Resume needs went away meanwhile; the panel
            # then shows the button disabled.
            if bpy.ops.solver.resume_from.poll():
                bpy.ops.solver.resume_from("INVOKE_DEFAULT", checked=True)
        return None

    once(_open)


# [node] action.resume_simulation_from
# [feature] op:solver.resume_from
@refuse_when_unavailable
class SOLVER_OT_ResumeFrom(AsyncOperator):
    """Continue the simulation from a saved state picked in a dialog. Nothing is re-uploaded or rebuilt, so it is refused when the geometry or parameters have changed since the last upload."""

    bl_idname = "solver.resume_from"
    bl_label = "Resume"
    cancel_message = "Canceled before resuming."

    # The panel's button sets ``staged``; ``checked`` is set for the press that
    # shows the picker once the guards have passed, and for its OK.
    # [feature] prop:SOLVER_OT_ResumeFrom.staged
    staged: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore
    # [feature] prop:SOLVER_OT_ResumeFrom.checked
    checked: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    timeout: float = 86400.0
    auto_redraw: bool = True
    _open_picker = False
    _refused = ""

    @classmethod
    def poll(cls, context):
        if not _poll_passes(cls) or not _poll_frame_delivery(cls) or not _poll_frames_landed(cls):
            return False
        if is_bake_running():
            return False
        if foreign_upload_and_no_objects(context.scene):
            cls.poll_message_set(iface_(_NOTHING_OF_THIS_FILE))
            return False
        status = com.info.status
        response = com.info.response
        # Resume stays available not only in the normal RESUMABLE state but also
        # after a failed simulation, as long as the server still holds at least
        # one saved checkpoint to load from. saved_state_frames() reads the
        # cached status response (no network), so this is cheap for poll().
        return (
            not com.busy()
            and not _staged_encode_active()
            and status in (RemoteStatus.RESUMABLE, RemoteStatus.SIMULATION_FAILED)
            and com.is_connected()
            and com.is_server_running()
            and com.info.status.ready()
            and not is_running(response)
            and len(com.saved_state_frames()) > 0
        )

    def invoke(self, context, event):
        # Run the drift guards BEFORE opening the checkpoint picker, so the user
        # is told to Transfer / Update Params up front instead of after choosing
        # a checkpoint. Resume does NOT re-upload or rebuild; it continues the
        # simulation already on the server from the chosen checkpoint (a rebuild
        # happens only on "Transfer" or "Update Params"). So, like
        # Run, refuse
        # when the live encoding has drifted from what the server last echoed: a
        # geometry change invalidates the cached state entirely (a fresh
        # Transfer + Run is required), and a param change must be pushed via
        # "Update Params" (which preserves the checkpoints) before
        # resuming.
        # The panel's press (``staged``) runs the guards a slice at a time, and
        # their last stage opens the picker (``checked``); a script's runs them
        # here.
        if self.checked or not self.staged:
            if not self.checked and _refuse_drifted_resume(self, context):
                return {"CANCELLED"}
            state = get_addon_data(context.scene).state
            state.checkpoint_frames.clear()
            for frame in saved_checkpoint_frames(state, com.saved_state_frames()):
                item = state.checkpoint_frames.add()
                item.frame = frame
            state.checkpoint_frames_index = (
                len(state.checkpoint_frames) - 1
                if len(state.checkpoint_frames) else -1
            )
            return context.window_manager.invoke_props_dialog(self, width=420)
        error = _check_project_name_sync(context, wait=False)
        if error:
            self.report({"ERROR"}, error)
            return {"CANCELLED"}

        def open_picker(_context):
            self._open_picker = True

        return self.start_stages(context, _resume_check_stages(self, context) + [
            ("Opening checkpoints...", open_picker),
        ])

    def draw(self, context):
        state = get_addon_data(context.scene).state
        layout = self.layout
        if len(state.checkpoint_frames):
            layout.label(text="Resume from saved checkpoint:")
            layout.template_list(
                "SOLVER_UL_CheckpointFrames", "",
                state, "checkpoint_frames",
                state, "checkpoint_frames_index",
                rows=4,
            )
        else:
            # [feature] hint:SOLVER_OT_ResumeFrom.no_saved_checkpoints_available
            layout.label(text="No saved checkpoints available.", icon="ERROR")

    def execute(self, context):
        _say_wind(self, context)
        _say_sand(self, context)
        _say_inflation(self, context)
        # The drift guards ran in invoke() so the user hears of a drift before
        # choosing, and run again here: timers keep running while the dialog
        # is open, so an MCP call can change the scene before its OK, and a
        # script runs this without the dialog at all. Blender asks the poll
        # again at the OK, but the drift test is not part of the poll.
        if not (self.staged or self.checked):
            # A script or an MCP call: it needs the answer from this call.
            if _refuse_drifted_resume(self, context):
                return {"CANCELLED"}
            return self._resume_chosen(context)
        # The dialog's OK: the row chosen is read now, and the guards run a
        # slice at a time before it is resumed.
        state = get_addon_data(context.scene).state
        frames = state.convert_checkpoint_frames_to_list()
        index = int(state.checkpoint_frames_index)
        chosen = frames[index] if 0 <= index < len(frames) else None
        error = _check_project_name_sync(context, wait=False)
        if error:
            self.report({"ERROR"}, error)
            return {"CANCELLED"}

        def resume(context):
            if self._resume_frame(context, chosen) == {"CANCELLED"}:
                raise StageAbort(self._refused)

        return self.start_stages(context, _resume_check_stages(self, context) + [
            ("Starting solver...", resume),
        ])

    def _resume_chosen(self, context):
        state = get_addon_data(context.scene).state
        frames = state.convert_checkpoint_frames_to_list()
        index = int(state.checkpoint_frames_index)
        chosen = frames[index] if 0 <= index < len(frames) else None
        result = self._resume_frame(context, chosen)
        if result == {"CANCELLED"}:
            self.report({"ERROR"}, self._refused)
            return result
        self.setup_modal(context)
        return result

    def _resume_frame(self, context, chosen):
        """Resume from the checkpoint of Blender frame *chosen*, or leave why
        not in ``_refused``."""
        state = get_addon_data(context.scene).state
        if chosen is None:
            self._refused = iface_("Select a checkpoint frame to resume from.")
            return {"CANCELLED"}
        from_frame = blender_frame_to_checkpoint(
            chosen, resolve_start_frame(state))
        # The rows were listed when the dialog opened, and timers run while it
        # is open: a project or connection change, or a new run, leaves rows
        # naming checkpoints the server no longer holds.
        if from_frame not in com.saved_state_frames():
            self._refused = iface_(
                "The saved checkpoints changed since they were listed; "
                "open Resume again.")
            return {"CANCELLED"}
        warning = past_last_frame_warning(context, from_frame)
        if warning:
            self.report({"WARNING"}, warning)
        if context.screen and context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
        from ..nodes import passes

        # The dialog can have been open while passes started.
        refusal = passes.step_refusal()
        if refusal:
            self._refused = refusal
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        passes.forget_ended()
        if not com.resume(context, from_frame=from_frame):
            self._refused = iface_(com.info.status.value)
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}

    def on_stages_done(self, context):
        if self._open_picker:
            # The guards passed: the picker is its own press of this operator.
            self.cleanup_modal(context)
            _open_checkpoint_picker(context.window)
            return {"FINISHED"}
        return None

    def is_complete(self) -> bool:
        status = com.info.status
        return status not in (
            RemoteStatus.SIMULATION_IN_PROGRESS,
            RemoteStatus.LOADING_SOLVER,
            RemoteStatus.STARTING_SOLVER,
        )

    def is_cancelled(self) -> bool:
        return com.is_aborting()


# [node] action.update_params
# [feature] op:solver.update_params
@refuse_when_unavailable
class SOLVER_OT_UpdateParams(AsyncOperator):
    """Update the parameters of the solver."""

    bl_idname = "solver.update_params"
    bl_label = "Update Params"
    cancel_message = "Canceled before the parameters were uploaded."

    # A script's call that answers later: the MCP tool sets it.
    # [feature] prop:SOLVER_OT_UpdateParams.staged
    staged: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    _mode = None
    timeout: float = 120.0
    auto_redraw: bool = True

    @classmethod
    def poll(cls, context):
        refusal = scene_job_refusal()
        if refusal:
            cls.poll_message_set(refusal)
            return False
        status = com.info.status
        response = com.info.response
        base = (
            (
                status == RemoteStatus.WAITING_FOR_BUILD
                or status
                in (
                    RemoteStatus.READY,
                    RemoteStatus.RESUMABLE,
                    RemoteStatus.SIMULATION_FAILED,
                )
            )
            and not _staged_encode_active()
            # The engine refuses a build while a request is in flight: the
            # click would encode the whole scene, then fail with the status
            # in place of the cause. Transfer is gated the same way, and on
            # there being dynamics to send.
            and not com.busy()
            and has_simulatable_dynamics(context.scene)
            and com.is_connected()
            and com.is_server_running()
            and com.info.status.ready()
            and not is_running(response)
        )
        # No drift-time gate here: enable whenever the system can
        # accept a param upload. If the live params already match what
        # the server holds, ``execute`` still uploads -- the result is
        # idempotent (the server mints a new upload_id but the hash is
        # the same), so a redundant click is at worst a no-op round
        # trip. Comparing hashes in ``poll`` requires either a
        # client-side cache (fragile -- PropertyGroup writes do not
        # fire ``depsgraph_update_post``, so the cache silently
        # freezes after a checkbox toggle) or a per-poll fresh hash
        # (stalls the UI on big scenes since Blender hits ``poll``
        # many times per redraw). Skipping the gate sidesteps both.
        return base

    def invoke(self, context, event):
        return self._start(context, at_once=False)

    def execute(self, context):
        _say_wind(self, context)
        _say_sand(self, context)
        _say_inflation(self, context)
        # A script needs the refusal from this call.
        return self._start(context, at_once=not self.staged)

    def _start(self, context, at_once):
        error = _check_project_name_sync(context, wait=at_once)
        if error:
            self.report({"ERROR"}, error)
            return {"CANCELLED"}
        self._payload = {}
        stages = [
            ("Encoding parameters...", self._stage_encode_params, _PARAM_UNITS),
            ("Uploading scene...", self._stage_upload),
        ]
        if not at_once:
            stages.insert(0, ("Waiting for the server...", _stage_project_answer))
        return self.start_stages(context, stages, at_once=at_once)

    def _stage_encode_params(self, context):
        if not com.normalized_remote_root():
            raise StageAbort(iface_("Not connected; cannot send parameters"))
        try:
            param, param_hash = yield from encode_param_steps(context)
        except (Cbor2NotInstalledError, ValueError) as e:
            raise StageAbort(str(e))
        why = upload_refusal(0, len(param))
        if why is not None:
            raise StageAbort(why)
        self._payload = {"param": param, "param_hash": param_hash}
        _report_fluid_volumes(self)

    def _stage_upload(self, context):
        # Upload param-only atomically + auto-build. data_size=0 tells
        # the server to keep the existing data.pickle untouched while a
        # fresh upload_id is minted against the new param. The param
        # hash rides along so the server's next status response echoes
        # the new fingerprint and ``poll`` re-disables this button. We
        # leave ``data_hash`` empty here: param-only uploads don't
        # touch the server's data fingerprint, so omitting it
        # preserves whatever's already on disk.
        landed = self._landed = threading.Event()

        scene = context.scene
        project = com.project_name
        param_hash = self._payload["param_hash"]

        def note_landed():
            landed.set()
            get_addon_data(scene).state.record_sent_upload(project, "", param_hash)

        if not com.build_pipeline(
            data=b"", param=self._payload["param"],
            param_hash=self._payload["param_hash"],
            preserve_output=True,
            message="Updating parameters...",
            on_landed=note_landed,
        ):
            # What is in the way, in the words the panel shows it.
            raise StageAbort(iface_(com.info.status.value))
        self._mode = "pipeline"

    def is_complete(self) -> bool:
        if self._mode != "pipeline":
            return False
        if com.busy():
            return False
        return com.info.status != RemoteStatus.BUILDING

    def is_cancelled(self) -> bool:
        return com.is_aborting()

    def on_complete(self, context):
        report_build_outcome_if_landed(self)


def local_animation_blocks_run(context) -> bool:
    """True when the scene holds a solved animation that Clear Local
    Animation could take away and nothing of the solver's is in flight: what
    keeps Run (and run_simulation) greyed.

    Recomputed on every redraw -- stateless, so it can never go stale the way
    a memoized flag can. scene_has_solver_cache answers for the same set of
    objects clear_animation_data clears, so a cache the Clear button cannot
    reach never keeps Run disabled. The Clear button polls on this AND on
    :func:`solver_cache_delete_refusal`; the jobs that refusal names refuse
    Run on their own, so Run's gate stays this predicate alone.
    """
    if is_bake_running():
        return False
    if com.busy() or com.animation.frame:
        return False
    response = com.info.response
    if is_running(response):
        return False
    from ..core.pc2 import scene_has_solver_cache
    return scene_has_solver_cache(context.scene)


def frame_delivery_refusal() -> str:
    """Why frames cannot be brought onto the scene now, or "".

    Render Animation plays the solver caches frame by frame and never looks
    at them again, so a Run, a Resume or a Fetch All, whose frames rewrite
    those caches and move the timeline, would hand it another solve part way
    through, and it would finish and report "finished" with a mix. A capture
    hides each recorded object's cache so that it records the deformers, and
    a frame arriving for an object with no cache yet gives it a shown one,
    which the capture would then record. Run, Resume, Resume From and Fetch
    All poll on this, and so do their MCP tools and the scripting API through
    them; Render Animation and the captures, the other way round, do not
    start while frames arrive (:func:`frames_arriving_refusal`).
    """
    from .debug_ops import is_render_anim_running
    from .dynamics.static_deform_ops import _resolve_refusal

    if is_render_anim_running():
        return iface_("Render Animation is in progress; wait for it to finish")
    # A bake reads each object's solver cache and deletes it at the end; a
    # staged encode (another Transfer or Run) uploads the scene the frames
    # would come from. Their buttons were greyed with no reason, and the MCP
    # tools answered only that the operator's conditions were not met.
    if is_bake_running():
        return iface_("A bake is in progress; wait for it to finish")
    if _staged_encode_active():
        return iface_("The scene is being encoded; wait for it to finish")
    if is_capture_running():
        return iface_("Static-collider capture is in progress; wait for it to finish")
    if is_pin_capture_running():
        return iface_("Pin-deformation capture is in progress; wait for it to finish")
    # A Resolve run moves the meshes the frames are applied to, and a Fetch
    # All and a Run's start key or put back every object's shape first.
    return _resolve_refusal()


def starting_refusal() -> str:
    """Why the solver caches cannot be written by anything else now because a
    run or a resume has been asked for and the server has not yet answered,
    or "". Its frames are applied as soon as it does, and a Run's start then
    clears the animation (:func:`run_start_refusal`); until the answer the
    last status still reads as before the request."""
    from ..core.state import Solver

    if engine.state.solver == Solver.STARTING:
        return iface_("A simulation is starting; wait for it to start or stop it")
    return ""


def run_start_refusal() -> str:
    """Why a mesh cannot be written now because a Run waits for the server to
    take it up, or "".

    Once taken up, the Run clears the animation and puts back the shape each
    object had when Run was pressed (``apply_animation_targets``); a vertex
    written meanwhile is overwritten by it, and a mesh whose vertices were
    added or removed gets the old shape on the vertices that are left. The
    buttons and tools that rewrite a mesh refuse on it
    (:func:`..mesh_ops.cleaning_ops.mesh_edit_refusal`).
    """
    if engine.state.run_clears_record:
        return iface_(
            "A Run is starting and puts back every object's shape once the "
            "server takes it up; wait for it to start"
        )
    return ""


def frames_arriving_refusal() -> str:
    """Why Render Animation, a capture or a Resolve run cannot start because
    frames are being brought onto the scene, or "": a fetch is downloading or
    applying them, or a simulation runs or starts, whose frames are applied
    as they come."""
    # A run's last live fetch downloads after the engine has moved on from
    # the run, with nothing queued yet: frames_arriving counts it.
    if com.frames_arriving():
        return iface_(
            "The solver is fetching or applying frames; wait for it to finish"
        )
    # The last status of a server that is gone (killed, crashed, stopped)
    # still reads as running, and brings no frames: what refuses then is the
    # stopped server, which the callers name.
    if com.is_server_running():
        refusal = _server_work_refusal()
        if refusal:
            return refusal
    return starting_refusal()


def _server_work_refusal() -> str:
    """Why the server's work stands in the way, or "": a simulation running
    (by its last answer, or by the engine, which takes an answer up on its
    next tick and still has the run's last frames to fetch then), or a build,
    each named as what it is."""
    from ..core.derived import is_sim_running_from_response
    from ..core.state import Solver

    response = com.info.response
    if is_sim_running_from_response(response) or engine.state.solver == Solver.RUNNING:
        return iface_("A simulation is running; wait for it to finish or stop it")
    if is_running(response):
        return iface_("The server is building the scene; wait for it to finish")
    return ""


def _poll_frames_landed(cls) -> bool:
    """False, with the reason as the poll message, while frames of an earlier
    fetch or of the run just ended are still on their way onto the scene
    (:func:`frames_arriving_refusal`).

    Resume and Resume From check the scene a slice per tick, and the frame
    pump writes each frame it applies between two slices, which the check
    reads as an edit and ends with "The scene was edited while preparing".
    A resume also rewrites the caches those frames are written to.
    """
    # A run still going or a build is named by the refusals of those states.
    if com.frames_arriving() and not _server_work_refusal():
        cls.poll_message_set(iface_(
            "The solver is fetching or applying frames; wait for it to finish"))
        return False
    return True


def _poll_passes(cls, *tools: str) -> bool:
    """False, with the reason as the poll message, while the passes have the
    solver and the scene (:func:`nodes.passes.step_refusal`)."""
    from ..nodes import passes

    refusal = passes.step_refusal(*tools)
    if refusal:
        cls.poll_message_set(refusal)
        return False
    return True


def _poll_frame_delivery(cls) -> bool:
    """False, with the reason as the poll message, while Render Animation or
    a capture runs (:func:`frame_delivery_refusal`)."""
    refusal = frame_delivery_refusal()
    if refusal:
        cls.poll_message_set(refusal)
        return False
    return True


def solver_cache_delete_refusal() -> str:
    """Why the solver caches cannot be deleted now, or "".

    Clear Local Animation and the scripting API's ``solver.clear()`` (the MCP
    tool clear_solver) delete every solved object's ContactSolverCache and PC2
    file and move the timeline. The jobs that run across timer ticks read
    those: a bake reads each object's PC2 and deletes it at the end, Render
    Animation plays the caches frame by frame, a capture and Resolve
    Intersections step or read the current frame (and put their own back at
    the end), and an encode reads the poses and the frame between its stages,
    which ``capture_refusal("BAKE")`` names. A fetch writes the caches and
    the record of fetched frames while the connection is busy or frames wait
    to be applied, and a running simulation keeps sending frames to apply.
    """
    from ..nodes import passes

    refusal = capture_refusal("BAKE") or passes.step_refusal(
        "clear_local_animation", "restore_original_meshes", "refine_shells")
    if refusal:
        return refusal
    return solver_writes_refusal()


def solver_writes_refusal() -> str:
    """Why nothing else may write the solver caches now, or "": a fetch
    writes them and the record of fetched frames while the connection is busy
    or frames wait to be applied, and a simulation that runs or starts sends
    frames to apply (and a Run's start clears them). A frame the frame pump
    has taken from the queue and not finished writing is a fetch's too: the
    queue is empty then, and the rest of the frame is written on later
    ticks."""
    if com.frames_arriving():
        return iface_(
            "The solver is fetching or applying frames; wait for it to finish"
        )
    if com.busy():
        # An upload, a build or another request in flight: named as such,
        # where it used to read as a fetch.
        return iface_("The connection is busy with another request; wait for it to finish")
    refusal = _server_work_refusal()
    if refusal:
        return refusal
    return starting_refusal()


def cache_folder_refusal() -> str:
    """Why the folder of the cache files cannot be moved now, or "".

    Migrate PC2 Cache moves every solver cache, capture and record file and
    rewrites the modifiers' paths. A bake, a capture, an encode, Render
    Animation and a Resolve run read those files across timer ticks
    (``capture_refusal("OTHER")``), and a fetch or a simulation writes into
    them (:func:`solver_writes_refusal`): a frame written after the move goes
    to the folder that is gone. Its button and the MCP tool migrate_pc2_cache
    read this.
    """
    return capture_refusal("OTHER") or solver_writes_refusal()


# [node] action.clear_local_animation
# [feature] op:solver.clear_animation
@refuse_when_unavailable
class SOLVER_OT_ClearAnimation(Operator):
    """Reset the position of the object."""

    bl_idname = "solver.clear_animation"
    bl_label = "Clear Local Animation"

    @classmethod
    def poll(cls, context):
        if not local_animation_blocks_run(context):
            return False
        refusal = solver_cache_delete_refusal()
        if refusal:
            cls.poll_message_set(refusal)
            return False
        return True

    def execute(self, context):
        if context.screen and context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
        # In one call: in slices, Blender evaluates the whole scene again after
        # each, which takes as long as the slice and more.
        clear_animation_data(context)
        return {"FINISHED"}


# [node] action.remove_stale_caches
# [feature] op:solver.remove_stale_caches
@refuse_when_unavailable
class SOLVER_OT_RemoveStaleCaches(Operator):
    """Remove ContactSolverCache modifiers left on objects that belong to no
    group, which is what duplicating a simulated object leaves behind. The
    PC2 files stay on disk: a copy's modifier normally points at the
    original's cache, and deleting that would take the original's animation
    with it. A curve that still plays a solve after its group was deleted loses
    the playback and its own cache file"""

    bl_idname = "solver.remove_stale_caches"
    bl_label = "Remove Stale Cache"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        # Render Animation plays every cache, these included, frame by frame.
        from .dynamics.group_ops import group_removal_refusal

        refusal = group_removal_refusal()
        if refusal:
            cls.poll_message_set(refusal)
            return False
        return bool(find_orphan_solver_caches())

    def execute(self, context):
        removed = [
            obj.name
            for obj in find_orphan_solver_caches()
            if remove_orphan_solver_cache(obj) or remove_orphan_curve_playback(obj)
        ]
        if not removed:
            # [feature] msg:SOLVER_OT_RemoveStaleCaches.no_stale_caches_to_remove
            self.report({"INFO"}, iface_("No stale caches to remove."))
            return {"CANCELLED"}
        # [feature] msg:SOLVER_OT_RemoveStaleCaches.removed_stale_cache_from
        self.report(
            {"INFO"},
            iface_("Removed stale cache from {names}.").format(
                names=", ".join(removed)
            ),
        )
        redraw_all_areas(context)
        return {"FINISHED"}


# Credit: recappingdude-code asked not to capture each deformation by hand
# (GitHub issue #79).
# [node] action.recapture_all_deformations
# [feature] op:solver.recapture_all_deformations
@refuse_when_unavailable
class SOLVER_OT_RecaptureAllDeformations(Operator):
    """Re-capture deformation for every deforming STATIC collider and every
    animated pin in one pass, so you don't have to capture each one by hand
    before Transfer. Runs the static-collider captures first, then the pin
    captures (the two share the depsgraph and can't run at once); progress
    and an Abort button appear below while it runs."""

    bl_idname = "solver.recapture_all_deformations"
    bl_label = "Re-capture All Deformations"
    bl_options = {"REGISTER", "UNDO"}

    _PHASE_STATIC = "STATIC"
    _PHASE_PIN = "PIN"

    @classmethod
    def poll(cls, context):
        # Disabled while any capture/bake is already in flight, and (the
        # "no capturable objects" case) when nothing across the active
        # groups needs a deformation capture. Cheap, draw-safe predicates
        # only: this runs on every panel redraw. The running-job test is the
        # one each capture's start refuses on.
        refusal = capture_start_refusal("STATIC")
        if refusal:
            cls.poll_message_set(refusal)
            return False
        # Fast stateless poll: early-returns on the first capturable static
        # via the cached uuid resolver (no per-object name reconciliation),
        # instead of building the full list with resolve_assigned per redraw.
        from .dynamics.static_deform_ops import scene_has_capturable_static
        from .dynamics.pin_capture_ops import scene_has_capturable_pin
        # Every pin's object from one walk of the file: a lookup by name per
        # pin made a redraw grow with the square of the object count, and the
        # first redraw after a file is opened, which knows no names yet, took
        # most of a second at 1600 pinned objects.
        with object_index():
            return bool(
                scene_has_capturable_static(context)
                or scene_has_capturable_pin(context)
            )

    def execute(self, context):
        from .dynamics.static_deform_ops import collect_capturable_static_objects
        from .dynamics.pin_capture_ops import collect_capturable_pins

        static_objs = collect_capturable_static_objects(context, allow_eval=True)
        self._queue = []
        if static_objs:
            self._queue.append((self._PHASE_STATIC, static_objs))
        # The pins are taken again when their phase starts: they are rows of
        # each group's pin list, and the list stays editable while the static
        # phase runs, so rows taken now could name other pins by then.
        if collect_capturable_pins(context):
            self._queue.append((self._PHASE_PIN, None))
        if not self._queue:
            # [feature] msg:SOLVER_OT_RecaptureAllDeformations.no_deformations_to_capture
            told(self).report({"WARNING"}, iface_("No deformations to capture"))
            return {"CANCELLED"}
        self._phase = None
        self._summary = {"objs": 0, "pins": 0}
        self._skipped = []
        if not self._start_next(context):
            # [feature] msg:SOLVER_OT_RecaptureAllDeformations.nothing_to_capture
            told(self).report({"WARNING"}, iface_("Nothing to capture"))
            return {"CANCELLED"}
        clear_outcome(RECAPTURE_ALL)
        self._scene_uid = context.scene.session_uid
        try:
            self._timer = attach_modal(self, context, 0.01)
        except BaseException:
            # No modal exists to end the capture job it started: the job flag
            # would stay set (refusing Bake, Capture and Resolve for the
            # session) and the solver caches stay hidden. The static, pin and
            # bake captures do the same.
            self._cleanup_active(context)
            raise
        redraw_all_areas(context)
        return {"RUNNING_MODAL"}

    def _start_next(self, context) -> bool:
        """Pop the next queued phase and start its job. Returns True once a
        job is running, False when the queue is exhausted (or the remaining
        phases all failed to start, each reported as a warning)."""
        from .dynamics import pin_capture_ops as pc
        from .dynamics import static_deform_ops as sd

        while self._queue:
            kind, payload = self._queue.pop(0)
            if kind == self._PHASE_STATIC:
                ok, err = sd.start_capture_for_objects(context, payload)
            else:
                ok, err = pc.start_capture_for_pins(
                    context, pc.collect_capturable_pins(context))
            if ok:
                self._phase = kind
                return True
            if err:
                # Kept for the outcome too: the status-bar line is gone when
                # the pass ends, and an MCP caller never sees it.
                self._skipped.append(err)
                told(self).report({"WARNING"}, err)
        self._phase = None
        return False

    def modal(self, context, event):
        if event.type != "TIMER" or not own_timer_event(self):
            return {"PASS_THROUGH"}
        from .dynamics import pin_capture_ops as pc
        from .dynamics import static_deform_ops as sd

        try:
            # Between its two phases the job belongs to no capture's own
            # check, and the pin phase would start on whatever scene is
            # active.
            reason = job_scene.changed(
                self._scene_uid,
                iface_(
                    "The active scene changed while the re-capture ran, so it "
                    "was stopped; run it again on the scene it was started on"
                ),
            )
            if reason:
                return self._abort(context, reason)
            if self._phase == self._PHASE_STATIC:
                more, aborted, err = sd.advance_capture(context)
                if aborted:
                    return self._abort(context, err)
                if not more:
                    n_objs, _ = sd.finalize_capture(context)
                    self._summary["objs"] += n_objs
                    sd.cleanup_capture(context)
                    if not self._start_next(context):
                        return self._finish(context)
                redraw_all_areas(context)
                return {"RUNNING_MODAL"}
            elif self._phase == self._PHASE_PIN:
                more, aborted, err = pc.advance_pin_capture(context)
                if aborted:
                    return self._abort(context, err)
                if not more:
                    n_pins, _ = pc.finalize_pin_capture(context)
                    self._summary["pins"] += n_pins
                    pc.cleanup_pin_capture(context)
                    if not self._start_next(context):
                        return self._finish(context)
                redraw_all_areas(context)
                return {"RUNNING_MODAL"}
            return self._finish(context)
        except Exception as exc:  # noqa: BLE001 — must restore state
            # The cleanup can raise too (a capture's frame restore fails where
            # the tick did): the outcome is recorded and the timer ended all
            # the same, and the cleanup's own error then propagates.
            try:
                self._cleanup_active(context)
            finally:
                try:
                    redraw_all_areas(context)
                    report_outcome(
                        self, RECAPTURE_ALL, "ERROR", self._with_kept(
                            iface_("Re-capture failed: {error}").format(error=exc)))
                finally:
                    self._end_timer(context, {"CANCELLED"})
            return {"CANCELLED"}

    def _cleanup_active(self, context):
        from .dynamics import pin_capture_ops as pc
        from .dynamics import static_deform_ops as sd

        phase, self._phase = self._phase, None
        if phase == self._PHASE_STATIC:
            sd.cleanup_capture(context)
        elif phase == self._PHASE_PIN:
            pc.cleanup_pin_capture(context)

    def _with_kept(self, message):
        """*message*, saying what the pass wrote before it stopped: the
        static captures are written when their phase ends, so a stop during
        the pin captures leaves them."""
        count = self._summary["objs"]
        if not count:
            return message
        return join("", [
            message, "" if message.endswith(".") else ".", " ",
            iface_(
                "The {count} STATIC collider(s) captured before this keep "
                "their new captures."
            ).format(count=count),
        ])

    def _abort(self, context, err):
        # A cleanup that raises still records the outcome and ends the timer.
        try:
            self._cleanup_active(context)
        finally:
            try:
                redraw_all_areas(context)
                if err:
                    report_outcome(
                        self, RECAPTURE_ALL, "ERROR", self._with_kept(err))
                else:
                    report_outcome(
                        self, RECAPTURE_ALL, "INFO",
                        self._with_kept(iface_("Re-capture aborted")))
            finally:
                self._end_timer(context, {"CANCELLED"})
        return {"CANCELLED"}

    def _finish(self, context):
        redraw_all_areas(context)
        parts = []
        if self._summary["objs"]:
            parts.append(iface_("{count} object(s)").format(count=self._summary["objs"]))
        if self._summary["pins"]:
            parts.append(iface_("{count} pin(s)").format(count=self._summary["pins"]))
        target = join(", ", parts) if parts else iface_("nothing")
        skipped = getattr(self, "_skipped", [])
        if skipped:
            message = iface_("Re-captured deformation for {target}; not captured: {why}").format(
                target=target, why=join("; ", skipped))
        else:
            message = iface_("Re-captured deformation for {target}").format(target=target)
        report_outcome(self, RECAPTURE_ALL, "WARNING" if skipped else "INFO", message)
        return self._end_timer(context, {"FINISHED"})

    def _end_timer(self, context, retval):
        wm = context.window_manager
        timer = getattr(self, "_timer", None)
        if timer is not None:
            wm.event_timer_remove(timer)
            self._timer = None
        return retval

    def cancel(self, context):
        record_canceled(RECAPTURE_ALL)
        try:
            self._cleanup_active(context)
        finally:
            self._end_timer(context, {"CANCELLED"})


# [node] action.clear_all_deformations
# [feature] op:solver.clear_all_deformations
@refuse_when_unavailable
class SOLVER_OT_ClearAllDeformations(Operator):
    """Delete every captured deformation cache in one pass: all STATIC-collider
    deform caches and all animated-pin captures across the active groups, plus
    any cache left behind by an object that was deleted or taken out of its
    group. The objects keep their deformers, so Re-capture All Deformations
    rebuilds the caches."""

    bl_idname = "solver.clear_all_deformations"
    bl_label = "Clear All Deformations"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        # Disabled while a job that reads the captures is in flight (a bake,
        # a capture, a Transfer encode, Render Animation, a Resolve run), and
        # (the "nothing to clear" case) when no cache exists across the
        # active groups.
        from .dynamics.static_deform_ops import capture_clear_refusal
        refusal = capture_clear_refusal()
        if refusal:
            cls.poll_message_set(refusal)
            return False
        # Stateless and fast: a global static-deform-cache check (in-memory +
        # one directory scan) instead of resolving every STATIC object by
        # UUID and stat-ing its PC2 per redraw. The pin side is already cheap.
        from ..core.pc2 import scene_has_static_deform_cache
        from .dynamics.pin_capture_ops import collect_pins_with_captured_anim
        return bool(
            scene_has_static_deform_cache(context.scene)
            or collect_pins_with_captured_anim(context)
        )

    def execute(self, context):
        from ..core.pc2 import clear_orphan_deform_caches, remove_static_deform_pc2
        from .dynamics.static_deform_ops import collect_objects_with_deform_cache
        from .dynamics.pin_capture_ops import (
            clear_captured_pin,
            collect_pins_with_captured_anim,
        )

        from ..core.pc2 import (
            deform_files_of_other_groups,
            get_pc2_path,
            static_deform_pc2_key,
        )

        n_objs = 0
        # A cache file the system refuses to delete stays, and stays in use;
        # the others are cleared and the report names what was left.
        failed = []
        # A collider another scene's group holds keeps its capture.
        claimed = deform_files_of_other_groups(context.scene)
        for obj in collect_objects_with_deform_cache(context):
            if os.path.basename(get_pc2_path(static_deform_pc2_key(obj))) in claimed:
                continue
            try:
                remove_static_deform_pc2(obj)
            except OSError as exc:
                failed.append(f"'{obj.name}': {exc}")
                continue
            n_objs += 1
        # Snapshot the pin specs before clearing (clearing only flips flags /
        # removes files, so indices stay valid, but snapshotting is clearer).
        n_pins = 0
        for gi, pi in collect_pins_with_captured_anim(context):
            try:
                if clear_captured_pin(context, gi, pi):
                    n_pins += 1
            except OSError as exc:
                failed.append(str(exc))
        # Whatever is left in the cache directory belongs to no object this
        # pass could reach: deleted objects, or objects taken out of a group.
        # poll() gates on that directory, so leaving these would keep the
        # button enabled forever while every click cleared nothing.
        n_orphans, orphan_failures = clear_orphan_deform_caches(context.scene)
        failed.extend(f"{name}: {exc}" for name, exc in orphan_failures)

        # One overlay refresh + invalidation after the whole batch.
        from .dynamics.overlay import apply_object_overlays
        from ..models.groups import invalidate_overlays
        apply_object_overlays()
        invalidate_overlays()
        redraw_all_areas(context)

        parts = []
        if n_objs:
            parts.append(iface_("{count} object(s)").format(count=n_objs))
        if n_pins:
            parts.append(iface_("{count} pin(s)").format(count=n_pins))
        if n_orphans:
            parts.append(iface_("{count} orphaned cache(s)").format(count=n_orphans))
        target = join(", ", parts) if parts else iface_("nothing")
        if failed:
            # [feature] msg:SOLVER_OT_ClearAllDeformations.cleared_deformation_cache_for_these_could
            self.report({"ERROR"}, iface_(
                "Cleared deformation cache for {target}; these could not be "
                "deleted and are still used: {failed}"
            ).format(target=target, failed="; ".join(failed)))
            return {"FINISHED"} if parts else {"CANCELLED"}
        # [feature] msg:SOLVER_OT_ClearAllDeformations.cleared_deformation_cache_for
        told(self).report({"INFO"}, iface_("Cleared deformation cache for {target}").format(target=target))
        return {"FINISHED"}


def _remove_made(path):
    """Remove the file or folder a step made, if the step got that far."""
    if os.path.isdir(path):
        shutil.rmtree(path)
    elif os.path.lexists(path):
        os.remove(path)


# [node] action.migrate_pc2_cache
# [feature] op:solver.migrate_pc2_folder
@refuse_when_unavailable
class SOLVER_OT_MigratePC2Folder(Operator):
    """Rename or copy data/<old>/ to match the current .blend basename
    and rewrite every ContactSolverCache modifier filepath in lockstep,
    so playback and overlay both read from one consistent location."""

    bl_idname = "solver.migrate_pc2_folder"
    bl_label = "Migrate PC2 Cache"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:SOLVER_OT_MigratePC2Folder.keep_copy
    keep_copy: BoolProperty(  # pyright: ignore
        name="Keep Copy",
        description="Preserve the old data/<name>/ folder as a backup "
        "(copy instead of rename)",
        default=True,
    )

    @classmethod
    def poll(cls, context):
        # The folder holds the caches a bake, a capture, an encode, Render
        # Animation and a Resolve run read across timer ticks; moving it
        # under one leaves it reading a folder that is gone.
        refusal = cache_folder_refusal()
        if refusal:
            cls.poll_message_set(refusal)
            return False
        return _detect_pc2_basename_mismatch(context) is not None

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=420)

    def draw(self, context):
        layout = self.layout
        mismatch = _detect_pc2_basename_mismatch(context)
        if mismatch:
            old_name, new_name = mismatch
            col = layout.column(align=True)
            col.label(text=iface_("From:  data/{old_name}/").format(old_name=old_name), icon="FILE_FOLDER")
            col.label(text=iface_("To:    data/{new_name}/").format(new_name=new_name), icon="FORWARD")
        layout.prop(self, "keep_copy")

    def execute(self, context):
        refusal = cache_folder_refusal()
        if refusal:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        mismatch = _detect_pc2_basename_mismatch(context)
        if mismatch is None:
            # [feature] msg:SOLVER_OT_MigratePC2Folder.no_migration_target_detected
            self.report({"ERROR"}, iface_("No migration target detected."))
            return {"CANCELLED"}
        old_name, new_name = mismatch
        blend_dir = os.path.dirname(bpy.data.filepath)
        old_dir = os.path.join(blend_dir, "data", old_name)
        new_dir = os.path.join(blend_dir, "data", new_name)

        from ..core.pc2 import (
            CAPTURES_CARRIED_FILENAME, move_cache_file, move_cache_folder)

        # A file renamed only in case ("Scene" to "scene") on a
        # case-insensitive file system: the new folder IS the old one, which
        # is renamed, not merged into itself or refused as already there.
        same = (os.path.isdir(old_dir) and os.path.isdir(new_dir)
                and old_dir.casefold() == new_dir.casefold()
                and os.path.samefile(old_dir, new_dir))
        if same and self.keep_copy:
            # [feature] msg:SOLVER_OT_MigratePC2Folder.data_and_data_are_one_folder
            self.report(
                {"ERROR"},
                iface_("data/{old_name}/ and data/{new_name}/ are one folder on "
                       "this file system, so a copy cannot be kept beside it: "
                       "migrate without keeping a copy").format(
                    old_name=old_name, new_name=new_name),
            )
            return {"CANCELLED"}
        # A Save As leaves the new folder holding the file's own captured
        # deformations, which stay; anything else there is not ours to merge.
        own = []
        if os.path.exists(new_dir) and not same:
            own = os.listdir(new_dir) if os.path.isdir(new_dir) else [new_name]
            if not os.path.isdir(new_dir) or any(
                name != CAPTURES_CARRIED_FILENAME
                and not is_capture_cache_name(name)
                for name in own
            ):
                # [feature] msg:SOLVER_OT_MigratePC2Folder.target_already_exists_and_is_non
                self.report(
                    {"ERROR"},
                    iface_("Target already exists and is non-empty, "
                           "resolve manually: {path}").format(path=new_dir),
                )
                return {"CANCELLED"}
        if os.path.isdir(new_dir) and not own and not same:
            # Empty directory — remove it so rename/copytree has a clean
            # destination (both os.rename and shutil.copytree refuse to
            # overwrite an existing dir, even an empty one).
            try:
                os.rmdir(new_dir)
            except OSError as exc:
                # [feature] msg:SOLVER_OT_MigratePC2Folder.could_not_remove_empty_target
                self.report(
                    {"ERROR"},
                    iface_("Could not remove empty target {path}: {error}").format(path=new_dir, error=exc),
                )
                return {"CANCELLED"}

        # What undoes each step taken, so a migration that fails part way
        # leaves no half-filled folder, which the next try would refuse.
        undo = []
        try:
            # The cache files are about to move.
            from ..core import cache_files
            cache_files.release_all()
            if own:
                # File by file beside the captures already there. After a
                # Save As none of the old folder's captures come; without
                # one, those the new folder lacks do.
                for name in os.listdir(old_dir):
                    if name in own or (CAPTURES_CARRIED_FILENAME in own
                                       and is_capture_cache_name(name)):
                        continue
                    source = os.path.join(old_dir, name)
                    target = os.path.join(new_dir, name)
                    if self.keep_copy:
                        undo.append(functools.partial(_remove_made, target))
                        # fluid_sim/ is a folder of its own.
                        copy = shutil.copytree if os.path.isdir(source) else shutil.copy2
                        copy(source, target)
                    else:
                        move_cache_file(source, target)
                        undo.append(functools.partial(move_cache_file, target, source))
            elif self.keep_copy:
                undo.append(functools.partial(_remove_made, new_dir))
                shutil.copytree(old_dir, new_dir)
            else:
                move_cache_folder(old_dir, new_dir)
        except OSError as exc:
            error = str(exc)
            for step in reversed(undo):
                try:
                    step()
                except OSError as left:
                    error += f"; {left}"
            self.report({"ERROR"}, iface_("Migration failed: {error}").format(error=error))
            return {"CANCELLED"}

        n_rewritten = 0
        for obj in bpy.data.objects:
            if obj.type != "MESH":
                continue
            mod = obj.modifiers.get(MODIFIER_NAME)
            if mod is None or not mod.filepath:
                continue
            # The folder as the modifier names it, not realpath's case on
            # disk: after a rename only in case, Windows already answers
            # with the new name and the stale path would be left.
            abs_path = os.path.normpath(bpy.path.abspath(mod.filepath))
            parent = os.path.dirname(abs_path)
            if os.path.basename(parent) != old_name:
                continue
            filename = os.path.basename(abs_path)
            new_abs = os.path.join(new_dir, filename)
            mod.filepath = bpy.path.relpath(new_abs)
            n_rewritten += 1
        for obj in bpy.data.objects:
            if obj.library is None and obj.get(CACHE_FOLDER_KEY) == old_name:
                obj[CACHE_FOLDER_KEY] = new_name
        from ..core.fluid_cache import follow_moved_folder
        follow_moved_folder()
        # Curves play from memory, loaded from the current folder: load
        # what has just arrived there.
        unload_curve_cache()
        refresh_curves_at_current_frame()

        try:
            from ..models.groups import invalidate_overlays
            invalidate_overlays()
        except Exception:
            pass

        action = iface_("copied") if self.keep_copy else iface_("moved")
        # [feature] msg:SOLVER_OT_MigratePC2Folder.migrated_modifier_path_s_data_to
        told(self).report(
            {"INFO"},
            iface_("Migrated {count} modifier path(s); "
                   "data/{old_name}/ {action} to data/{new_name}/").format(
                count=n_rewritten, old_name=old_name, action=action, new_name=new_name),
        )
        return {"FINISHED"}


def _lead_in_refused(op, context) -> bool:
    refusal = lead_in_keys_refusal(
        context.scene,
        resolve_start_frame(get_addon_data(context.scene).state))
    if refusal:
        op.report({"ERROR"}, refusal)
    return bool(refusal)


def _request_fetch(op, context) -> bool:
    """Ask for the Fetch All of *op*; False when it is not taken up."""
    # Keyed only once the request is taken up: keyed first, a refused one
    # left them on every object.
    op._fetch_id = com.fetch(context)
    if not op._fetch_id:
        return False
    prepare_animation_targets(context)
    # The scene the frames are applied to: the window may show another
    # one when the fetch ends. Kept by its session uid: an undo frees the
    # scene struct a held reference points at, and the fetch that had
    # applied every frame then ended in "StructRNA of type Scene has been
    # removed".
    op._scene_uid = context.scene.session_uid
    start_fetch(com.session_id)
    return True


# [node] action.fetch_animation
# [feature] op:solver.fetch_remote_data
@refuse_when_unavailable
class SOLVER_OT_FetchData(AsyncOperator):
    """Fetch data on the remote server."""

    bl_idname = "solver.fetch_remote_data"
    bl_label = "Fetch All Animation"
    cancel_message = "Canceled before the fetch was started."
    # The check only warns. The fetch before this one ends by moving the
    # timeline and playing it, which can come between two slices of the check.
    stages_send_scene = False

    timeout: float = 86400.0
    auto_redraw: bool = True
    # 0 until the request is taken up.
    _fetch_id = 0

    @classmethod
    def poll(cls, context):
        if not _poll_frame_delivery(cls):
            return False
        if is_bake_running() or not _panel_names_connected_project(context):
            return False
        # Frames still waiting to be applied, of an earlier fetch or of a run:
        # greyed with the reason, which the MCP tool gives too.
        refusal = frames_arriving_refusal()
        if refusal:
            cls.poll_message_set(refusal)
            return False
        if foreign_upload_and_no_objects(context.scene):
            cls.poll_message_set(iface_(_NOTHING_OF_THIS_FILE))
            return False
        response = com.info.response
        frame = response.get("frame", -1)
        frame = int(frame) if frame is not None else -1
        # Only where there are frames to fetch: with none, that is the reason.
        if frame > 0 and no_object_in_a_group(context.scene):
            cls.poll_message_set(iface_(
                "This scene has none of the simulated objects. Add a group, "
                "then Transfer"))
            return False
        status = com.info.status
        return (
            not com.busy()
            and not _staged_encode_active()
            and frame > 0
            and status in (RemoteStatus.READY, RemoteStatus.RESUMABLE, RemoteStatus.SIMULATION_FAILED)
            and com.is_connected()
            and com.is_server_running()
            and com.info.status.ready()
            and not is_running(response)
        )

    def invoke(self, context, event):
        # The button. The topology check reads the members of every pin, which
        # held the interface for half a second on 640,000 pinned vertices, so
        # it runs a slice at a time and the fetch is asked for after it.
        if _lead_in_refused(self, context):
            return {"CANCELLED"}
        return self.start_stages(context, [
            ("Checking scene geometry...", self._stage_check_topology,
             len(bpy.data.objects)),
            ("Checking the server's upload...", self._stage_check_upload,
             _geometry_units(context)),
            ("Starting fetch...", self._stage_fetch),
        ])

    def execute(self, context):
        # A script or an MCP call: it needs the answer from this call.
        if _lead_in_refused(self, context):
            return {"CANCELLED"}
        _warn_if_mesh_topology_stale(self, context)
        refusal = drain(_other_upload_refusal_steps(context))
        if refusal:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        if not _request_fetch(self, context):
            return not_taken_up(self)
        self.setup_modal(context)
        return {"RUNNING_MODAL"}

    def _stage_check_topology(self, context):
        yield from _warn_if_mesh_topology_stale_steps(self, context)

    def _stage_check_upload(self, context):
        refusal = yield from _other_upload_refusal_steps(context)
        if refusal:
            raise StageAbort(refusal)

    def _stage_fetch(self, context):
        if not _request_fetch(self, context):
            # What is in the way, in the words the panel shows it.
            raise StageAbort(iface_(com.info.status.value))

    def is_complete(self) -> bool:
        # A frame the pump holds part written is the fetch's last work.
        return not com.busy() and len(com.animation.frame) == 0 and not com.applying

    def on_timeout(self, context):
        report_outcome(self, FETCH, "ERROR", iface_("Operation timed out"))

    def cancel(self, context):
        # Before the request there is no fetch to record the end of.
        if self._fetch_id:
            record_canceled(FETCH)
        super().cancel(context)

    def on_failure(self, context, message):
        # The modal raised: get_fetch_status's last_fetch is how a client
        # reads the end of a Fetch All, and null there means one is running.
        report_outcome(self, FETCH, "ERROR", message)
        com.set_error(message)

    def on_complete(self, context):
        redraw_all_areas(context)
        if engine.state.completed_fetch != self._fetch_id:
            report_outcome(self, FETCH, "ERROR", iface_("Fetch did not finish: {reason}").format(
                reason=com.info.error or iface_("aborted or disconnected")))
            return
        scene = next((s for s in bpy.data.scenes
                      if s.session_uid == self._scene_uid), None)
        if scene is None:
            report_outcome(self, FETCH, "ERROR", iface_(
                "Fetch did not finish: {reason}").format(
                    reason=iface_("the scene it fetched for was removed")))
            return
        report_outcome(self, FETCH, "INFO", iface_("Animation data fetch finished."))
        state = get_addon_data(scene).state
        start_frame = resolve_start_frame(state)
        fetched = state.convert_fetched_frames_to_list()
        frame_count = max(fetched) if fetched else 0
        if frame_count > 0:
            # Start and End are the user's. Start is not written, and End is
            # only raised to hold the fetched frames.
            scene.frame_end = max(scene.frame_end, frame_count + start_frame)

        # Playback begins where the user's timeline begins.
        scene.frame_set(scene.frame_start)
        # animation_play toggles: one the artist started while the frames came
        # would be paused by it.
        if context.scene == scene and not (context.screen and context.screen.is_animation_playing):
            bpy.ops.screen.animation_play()


# [node] action.delete_remote_data
# [feature] op:solver.delete_remote_data
@refuse_when_unavailable
class SOLVER_OT_DeleteRemoteData(AsyncOperator):
    """Delete data on the remote server."""

    bl_idname = "solver.delete_remote_data"
    bl_label = "Delete Remote Data"

    timeout: float = 60.0
    auto_redraw: bool = True

    @classmethod
    def poll(cls, context):
        if not _poll_passes(cls) or not _panel_names_connected_project(context):
            return False
        response = com.info.response
        if response is None:
            return False
        data_stat = response.get("data", None)
        # Positive check: enable only when the cached server response
        # affirmatively reports READY. The earlier `!= "NO_DATA"` form
        # also passed when the cache was empty (response cleared on
        # disconnect, no poll back yet) or the field was missing, which
        # left the button live during the reconnect window before the
        # first poll lands. status.in_progress() covers the local-side
        # window right after Run/Resume/Fetch is clicked; is_running
        # only flips once the remote echoes BUSY, which can lag a tick.
        # A staged encode (Transfer, Update Params, Run) is not busy yet: it
        # dispatches only on its last stage, which would then upload onto, or
        # start a run on, the data deleted under it.
        return (
            not com.busy()
            and not _staged_encode_active()
            and data_stat == "READY"
            and com.is_connected()
            and com.is_server_running()
            and com.info.status.ready()
            and not com.info.status.in_progress()
            and not is_running(response)
        )

    def execute(self, context):
        if not com.query(_DELETE_QUERY, _DELETE_MESSAGE):
            return not_taken_up(self)
        self.setup_modal(context)
        return {"RUNNING_MODAL"}

    def is_complete(self) -> bool:
        response = com.info.response
        if response is not None and response.get("data", None) == "NO_DATA":
            return True
        # A delete the server refuses ends the query with an answer that
        # still says READY: nothing else ends this modal before its timeout,
        # which then reported "Operation timed out" and not the refusal. The
        # query was taken up (busy) when execute returned, so a state that is
        # not busy any more is its end: the answer may come, and be processed
        # by the engine's tick, before the modal's first look.
        return not com.busy()

    def on_complete(self, context):
        redraw_all_areas(context)
        response = com.info.response
        if response is None or response.get("data", None) != "NO_DATA":
            self.report({"ERROR"}, com.server_error or iface_("The server did not delete the data."))
            return
        # [feature] msg:SOLVER_OT_DeleteRemoteData.remote_data_deleted_successfully
        self.report({"INFO"}, iface_("Remote data deleted successfully."))


classes = (
    SOLVER_PT_SolverPanel,
    SOLVER_OT_EncodeCancel,
    SOLVER_OT_CheckStartPose,
    SOLVER_OT_SelectSqueezed,
    SOLVER_OT_SelectStartFinding,
    SOLVER_OT_Transfer,
    SOLVER_OT_Run,
    SOLVER_OT_Resume,
    SOLVER_OT_ResumeFrom,
    SOLVER_OT_ClearAnimation,
    SOLVER_OT_RemoveStaleCaches,
    SOLVER_OT_RecaptureAllDeformations,
    SOLVER_OT_ClearAllDeformations,
    SOLVER_OT_MigratePC2Folder,
    SOLVER_OT_UpdateParams,
    SOLVER_OT_DeleteRemoteData,
    SOLVER_OT_FetchData,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    unregister_classes(classes)
