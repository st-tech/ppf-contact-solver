# File: tailor_panel.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Tailor panel: one gesture. Select a run of edges on one piece, a run on
# the other, press Sew. The seams of every merge pair are listed below.
#
# Draw cost: the edit-mode readout walks the edges of the objects in Edit Mode
# only while edges are selected and under a size cap, once per change of the
# selection or of a mesh (``_runs_cache``); the seam list parses the
# stored JSON once per string (``_seam_cache``). The ease and tie chips of the
# rows come from ``_info_of``: one ``seam_stats`` per seam, each piece read
# once per redraw, kept for ``_INFO_TTL`` seconds per pair and skipped on pieces
# over ``_INFO_MAX_WORK``. After that they are read again only when a mesh, a place,
# the frame or a setting they depend on changed.

import re
import textwrap
import time
from itertools import chain

import bpy  # pyright: ignore

from bpy.props import IntProperty, StringProperty  # pyright: ignore
from bpy.types import Operator, Panel  # pyright: ignore

from ...core import edit_sync, seam_joins, selection, sew_first
from ...core.op_reports import told
from ...core.selection import selected_objects
from ...core.availability import refuse_when_unavailable
from ...core.utils import get_category_name
from . import start_frame_ops
from .utils import dialog_target_changed
from ..icons import ICON_NAMES, icon_id
from ...i18n.text import iface_, tip_
from ...mesh_ops import carry_ops, fasten_ops, finished_ops, fold_ops, fuzz_ops, hold_ops, seam_ops, tack_ops, trim_ops, wear_ops
from ...models.groups import get_addon_data, has_addon_data, iterate_active_object_groups, member_index, member_memo, member_rows

# Above this many edges a mesh is not walked on redraw; the count is shown.
_MAX_EDGES_READOUT = 200_000
# Seconds the row chips of a pair are kept before the lengths are read again.
_INFO_TTL = 2.0
# Skip the chips when (vertices of A + B) x seams exceeds this.
_INFO_MAX_WORK = 400_000

# ease_level of seam_stats -> icon of the chip
_LEVEL_ICON = {
    "matched": "ease_matched",
    "ease": "ease_ok",
    "heavy": "ease_heavy",
    "mismatch": "ease_mismatch",
    "pleated": "pleat",
}
_EASE_MODES = (
    ("uniform", "ease_uniform"),
    ("middle", "ease_middle"),
    ("start", "ease_start"),
    ("end", "ease_end"),
)
# A seam that starts this far open, as a part of the body's size, is still to
# be brought together: 2.5 cm on a figure of 1.7 m.
_OPEN = 0.015
_EASE_POWERS = (2.0, 3.0, 4.0)
# The part of a row its word takes: no word is cut in a sidebar of the width
# Blender opens it with.
_WORD = 0.38
# Letters of an error on one line of the panel
_ERROR_WIDTH = 44

# pair index -> (stored string, parsed seams)
_seam_cache: dict[int, tuple[str, list]] = {}
# pair index -> (time, key, {"problem": str | None, "fold": str | None, "stats": [dict | None]}, what it was made of)
_info_cache: dict[int, tuple[float, tuple, dict, tuple]] = {}
# The last piece whose fold lines were checked: "key", "time" and "issue"
_fold_cache: dict = {}
# The same of the last tack checked
_tack_cache: dict = {}
# The runs selected in Edit Mode: "key" and "found"
_runs_cache: dict = {}


def _seams_of(pair_index, pair):
    from ...mesh_ops import seam_ops

    raw = getattr(pair, "seams_json", "") or ""
    hit = _seam_cache.get(pair_index)
    if hit is not None and hit[0] == raw:
        return hit[1]
    seams = seam_ops.read_seams(pair) if raw else []
    _seam_cache[pair_index] = (raw, seams)
    return seams


def selection_runs(context):
    """The runs of selected edges of the objects in Edit Mode.

    ``(runs, note)``: ``runs`` is ``[(object name, length, vertices, closed)]``
    in world units, the active object first; ``note`` is a reason string when
    the selection could not be read (else ``""``). The panel shows the first
    two, so only they are measured: the rest have None for length and
    vertices, since Select All gives a run for nearly every edge.

    Every redraw asks, so the answer is kept while Blender reports no update of
    a mesh, which a change of the selection is too.
    """
    from ...core.pattern import pattern_layer
    from ...mesh_ops.seam_ops import pattern_settings

    if selection.mode(context) != "EDIT_MESH":
        return [], "Enter Edit Mode and select edges"
    objs = [o for o in selection.objects_in_mode(context) if o.type == "MESH"]
    # What was selected and not reported yet is reported first.
    context.evaluated_depsgraph_get()
    settings = [pattern_settings(context.scene, o) for o in objs]
    active = selection.active_object(context)
    key = (edit_sync.touches(), active and active.session_uid, [
        (o.session_uid, o.name, o.data.total_edge_sel, o.data.total_vert_sel, tuple(map(tuple, o.matrix_world)), how,
         getattr(pattern_layer(o.data, how[0]), "name", None) if how else None) for o, how in zip(objs, settings)])
    if _runs_cache.get("key") != key:
        _runs_cache.update(key=key, found=_selection_runs_now(context, objs, settings))
    return _runs_cache["found"]


def _selection_runs_now(context, objs, settings):
    import bmesh  # pyright: ignore
    import numpy as np

    from ...core.pattern import missing_layer
    from ...core.seam import chain_length, chains_from_edges

    how = dict(zip(objs, settings))
    active = selection.active_object(context)
    objs.sort(key=lambda o: o is not active)
    out = []
    for obj in objs:
        mesh = obj.data
        if mesh.total_edge_sel == 0:
            continue
        if len(mesh.edges) > _MAX_EDGES_READOUT:
            return [], "Mesh too large for the live readout"
        bm = bmesh.from_edit_mesh(mesh)
        edges = [(e.verts[0].index, e.verts[1].index) for e in bm.edges if e.select]
        mw = obj.matrix_world
        # A piece cut from a flat pattern is measured on it, as its seams are.
        settings = how[obj]
        if settings is not None:
            why = missing_layer(obj, settings[0])
            if why is not None:
                return [], why
            uvs = bm.loops.layers.uv
            layer = uvs.get(settings[0]) if settings[0] else uvs.active
        there = {v.index for v in bm.verts if v.select and (settings is None or v.link_loops)}
        if not there.issuperset(chain.from_iterable(edges)):
            return [], "The selection holds an edge of no face"
        bm.verts.ensure_lookup_table()

        def place(vertex):
            v = bm.verts[vertex]
            return (mw @ v.co)[:] if settings is None else (*(v.link_loops[0][layer].uv * settings[1]), 0.0)

        runs = chains_from_edges(edges)
        shown = max(2 - len(out), 0)
        for run, closed in runs[:shown]:
            pts = np.array([place(i) for i in run], dtype=np.float64)
            if closed:
                pts = np.vstack([pts, pts[:1]])
            out.append((obj.name, chain_length(pts), len(run), closed, pts))
        out += [(obj.name, None, len(run), closed, None) for run, closed in runs[shown:]]
    return out, ""


def _stats_or_reason(scene, pair, si, arrays):
    """``seam_stats``, or ``{"error": reason}`` the rows draw as a warning."""
    from ...mesh_ops import seam_ops

    try:
        return seam_ops.seam_stats(scene, pair, si, arrays)
    except ValueError as exc:
        return {"error": str(exc)}


def _facts_of(scene, uuid):
    """What the length, the ease and the start gap of a seam depend on of the
    piece *uuid*, but for its mesh, of which Blender reports every change."""
    from ...core.pattern import pattern_layer
    from ...core.uuid_registry import get_object_by_uuid
    from ...mesh_ops import seam_ops
    from ...models.material_maps import eases_in

    def read():
        obj = get_object_by_uuid(uuid) if uuid else None
        if obj is None or obj.type != "MESH":
            return None
        how = seam_ops.pattern_settings(scene, obj)
        return (
            obj.session_uid, obj.name, obj.data.session_uid, obj.mode, tuple(map(tuple, obj.matrix_world)),
            how, getattr(pattern_layer(obj.data, how[0]), "name", None) if how else None,
            seam_ops.snap_ops._get_pair_contact_gaps(scene, obj, obj)[0],
            [(group.uuid, group.object_type, eases_in(group)) for group, _row in member_rows(scene, uuid)])
    return member_memo(("seam facts", scene.session_uid, uuid), read)


def _info_of(scene, pi, pair, seams, arrays):
    """``{"problem", "fold", "stats"}`` of a pair: why its seams are stale, why
    a welded one cannot fold, and per seam the length/ease/ties (None when unknown). Kept for ``_INFO_TTL`` s,
    and for as long as nothing it is made of changed."""
    from ...mesh_ops import seam_ops

    raw = getattr(pair, "seams_json", "") or ""
    key = (raw, pair.weld, len(getattr(pair, "cross_stitch_json", "") or ""))
    now = time.monotonic()
    hit = _info_cache.get(pi)
    if hit is not None and hit[1] == key and now - hit[0] < _INFO_TTL:
        return hit[2]
    # A frame change moves what is animated without a report.
    made_of = (edit_sync.touches(), scene.session_uid, scene.frame_current, scene.frame_subframe, bpy.app.translations.locale,
               _facts_of(scene, pair.object_a_uuid), _facts_of(scene, pair.object_b_uuid))
    if hit is not None and hit[1] == key and hit[3] == made_of:
        _info_cache[pi] = (now, *hit[1:])
        return hit[2]
    info = {"problem": seam_ops.seam_problem(scene, pair), "fold": None, "stats": [None] * len(seams)}
    if info["problem"] is None and (pair.weld or any(map(seam_ops.one_cloth, seams))):
        info["fold"] = seam_ops.fold_problem(scene, pair)
    if info["problem"] is None:
        source, target = seam_ops.pair_roles(scene, pair)
        if source is not None and source.type == "MESH" and target.type == "MESH":
            work = (len(source.data.vertices) + len(target.data.vertices)) * len(seams)
            if work <= _INFO_MAX_WORK:
                for si in range(len(seams)):
                    info["stats"][si] = _stats_or_reason(scene, pair, si, arrays)
    _info_cache[pi] = (now, key, info, made_of)
    return info


def _pair_problem(runs, note):
    if note:
        return note
    if len(runs) == 0:
        return "Select a run of edges on piece A"
    if len(runs) == 1:
        return "Now select a run of edges on piece B"
    if len(runs) > 2:
        return iface_("{count} runs selected; keep exactly two").format(count=len(runs))
    return ""


def _chip(layout, icon, text=""):
    """One icon and a short figure: the unit every row is made of."""
    layout.label(text=text, icon_value=icon_id(icon))


def _lead(layout, icon, factor=0.14, text=""):
    """``(lead, rest)`` of a row: a fixed icon cell with a short word, then the controls."""
    split = layout.split(factor=factor, align=True)
    _chip(split.row(), icon, text)
    return split.row(align=True)


def _seam_op(layout, idname, icon, pi, si, text="", **kwargs):
    """An icon button (with a short word if *text*) of the operators that take a pair and a seam."""
    op = layout.operator(idname, text=text, icon_value=icon_id(icon), **kwargs)
    op.pair_index = pi
    op.seam_index = si
    return op


def _ease_chip(layout, percent, level, taken_up=False):
    """The ease of a seam: red when it will pull, amber when it is large and
    something takes it up."""
    row = layout.row(align=True)
    large = level in ("heavy", "mismatch")
    row.alert = large and not taken_up
    icon = _LEVEL_ICON[level]
    if large:
        icon = "ease_heavy" if taken_up else "ease_mismatch"
    _chip(row, icon, f"{round(percent, 1) + 0.0:+.1f}%")


def _draw_step_strip(layout, context):
    """The two runs picked in Edit Mode, the ease between them, and Sew."""
    from ...core.seam import ease_level, ease_percent

    runs, note = selection_runs(context)
    problem = _pair_problem(runs, note)
    split = layout.split(factor=0.7, align=True)
    col = split.column(align=True)
    for i, icon in enumerate(("run_a", "run_b")):
        row = col.row(align=True)
        if i < len(runs):
            name, length, _n, _closed, _pts = runs[i]
            _chip(row, icon, f"{name}  {length:.3f}")
        else:
            row.active = False
            _chip(row, icon)
    row = col.row(align=True)
    if len(runs) > 2:
        row.alert = True
        _chip(row, "warn", str(len(runs)))
    elif not problem:
        ease = ease_percent(runs[0][4], runs[1][4])
        _ease_chip(row, ease, ease_level(ease))
    else:
        row.active = False
        _chip(row, "ease_ok")
    sew = split.column(align=True)
    sew.scale_y = 3.0
    if not problem:
        sew.operator("object.tailor_sew_selected", text="", icon_value=icon_id("sew"))


def _members(scene, object_type):
    """How many objects sit in active groups of *object_type*."""
    return sum(len(g.assigned_objects) for g in iterate_active_object_groups(scene)
               if g.object_type == object_type)


def _bodies(scene):
    """The included objects of the active Static groups."""
    from ...core.uuid_registry import get_object_by_uuid

    rows = [row for g in iterate_active_object_groups(scene) if g.object_type == "STATIC"
            for row in g.assigned_objects if row.included and row.uuid]
    return [obj for obj in (get_object_by_uuid(row.uuid) for row in rows) if obj is not None]


def _fabric_group(context):
    """The Shell group the fabric row shows: the active piece's, else the first."""
    from ...core.uuid_registry import get_object_uuid

    groups = [g for g in iterate_active_object_groups(context.scene)
              if g.object_type == "SHELL" and len(g.assigned_objects)]
    active = selection.active_object(context)
    uuid = get_object_uuid(active) if active is not None else ""
    return next((g for g in groups if uuid and any(a.uuid == uuid for a in g.assigned_objects)),
                groups[0] if groups else None)


def _draw_start(layout, context, pieces):
    """Make Cloth and Body, large until there is cloth and then with how many
    there are, and the fabric."""
    bodies = _members(context.scene, "STATIC")
    row = layout.row(align=True)
    row.scale_y = 1.2 if pieces else 2.0
    cloth = iface_("Cloth {n}").format(n=pieces) if pieces else iface_("Cloth")
    body = iface_("Body {n}").format(n=bodies) if bodies else iface_("Body")
    # With nothing selected to add, what there is stays as a figure.
    picked = any(o.type == "MESH" for o in selected_objects(context))
    for n, idname, text, icon in ((pieces, "object.tailor_make_cloth", cloth, "make_cloth"),
                                  (bodies, "object.tailor_make_body", body, "make_body")):
        if picked or not pieces:
            row.operator(idname, text=text, icon_value=icon_id(icon))
        elif n:
            _chip(row, icon, text)
    group = _fabric_group(context)
    if group is not None:
        row = layout.row(align=True)
        row.prop(group, "material_preset_selection", text="", icon_value=icon_id("fabric"))


def _active_piece(context):
    """The active cloth piece in Object Mode, or None."""
    return fold_ops.fold_piece(context) if selection.mode(context) == "OBJECT" else None


def _draw_sew(layout, context, pieces):
    """Tailor Mode and Find, once there is cloth to sew."""
    from .tailor_mode import _live

    running = _live["session"] is not None
    if not pieces and not running:
        return
    row = layout.row(align=True)
    row.scale_y = 1.8
    row.operator("object.tailor_mode", text=iface_("Tailor Mode"), icon_value=icon_id("tailor_mode"), depress=running)
    if pieces > 1:
        # It shows what it finds as ghosts, and a click keeps one.
        row.operator("object.tailor_mode", text=iface_("Find Seams"), icon_value=icon_id("find_seams")).find = True
    if _active_piece(context) is not None:
        # A curved piece is laid flat before it is sewn.
        row.operator("object.tailor_flatten", text="", icon="UV")


def _draw_arrange(layout):
    """Arrange, once pieces are sewn."""
    row = layout.row(align=True)
    row.scale_y = 1.4
    row.operator("object.tailor_arrange", text=iface_("Arrange"), icon_value=icon_id("arrange"))


def _draw_check(layout, context):
    """Check Start Pose with what it found: a green tick, or in red how much
    is wrong and of which kind."""
    from ...core import start_marks
    from .overlay import object_update_epoch

    found = start_marks.result(context.scene, object_update_epoch())
    row = layout.row(align=True)
    row.scale_y = 1.4
    if found is None:
        row.operator("solver.check_start_pose", text=iface_("Check"), icon_value=icon_id("check"))
        return
    split = row.split(factor=0.5, align=True)
    split.operator("solver.check_start_pose", text=iface_("Check"), icon_value=icon_id("check"))
    said = split.row(align=True)
    # A note has a line of its own and is not a thing wrong.
    wrong_counts = {kind: n for kind, n in found.items() if kind not in ("squeezed", "in_the_way")}
    count = sum(wrong_counts.values())
    words = {"crossing": iface_("Crossing {n}"), "too_close": iface_("Close {n}"),
             "over_strain": iface_("Stretched {n}"), "off_pattern": iface_("Off size {n}"),
             "refused": iface_("Refused {n}"), "blocked": iface_("Blocked {n}"),
             "not_checked": iface_("Unchecked {n}")}
    # A kind without a word here still counts, so a tick means nothing is wrong.
    wrong = [words[kind].format(n=n) if kind in words else str(n) for kind, n in wrong_counts.items() if n]
    said.alert = bool(count)
    said.alignment = "CENTER"
    _chip(said, "warn" if count else "ok", (wrong[0] if len(wrong) == 1 else str(count)) if count else iface_("Ready"))
    if len(wrong) > 1:
        kinds = layout.row(align=True)
        kinds.alert = True
        for text in wrong:
            kinds.label(text=text)
    squeezed = start_marks.squeezed()
    if squeezed:
        # The worst patch is the first; a click selects it.
        layout.operator("solver.select_squeezed", icon="RESTRICT_SELECT_OFF",
                        text=iface_("Squeezed {n}, down to {percent}%").format(
                            n=len(squeezed), percent=round(squeezed[0][1]))).index = 0
    for index, (kind, name, _wanted) in enumerate(start_marks.picks()[:4]):
        said_of = {"stitches": iface_("Stitches apart in {name}"), "loose": iface_("{name} is not sewn"),
                   "blocked": iface_("Stitches blocked by {name}"),
                   "in_the_way": iface_("{name} is in a stitch's way"),
                   "fine": iface_("{name} is too fine for its contact gap"),
                   "short": iface_("Edges too short in {name}")}
        text = said_of[kind].format(name=name)
        layout.operator("solver.select_start_finding", icon="RESTRICT_SELECT_OFF", text=text).index = index
    if found.get("over_strain"):
        easing = set(start_marks.easing())
        for group in iterate_active_object_groups(context.scene):
            if group.uuid in easing:
                layout.prop(group, "ease_in", toggle=True, icon="IPO_EASE_IN")
        layout.label(text=iface_("Or scale the pieces up"), icon="FULLSCREEN_ENTER")
    slides = hold_ops.found(context.scene, object_update_epoch())
    if slides:
        split = layout.split(factor=0.5, align=True)
        split.operator("object.tailor_hold", text=iface_("Hold"), icon_value=icon_id("hold")).sliding = True
        far = split.row(align=True)
        far.alignment = "CENTER"
        _chip(far, "slides", iface_("Slides {n} cm").format(n=round(100.0 * max(s["slides"] for s in slides))))


def _draw_finished(layout, context, shown):
    """Finished View, pressed in while it is on: the look of the view, the firm
    edge of the active piece, and what makes the view again, red when it has to be."""
    row = layout.row(align=True)
    row.scale_y = 1.4
    label, icon = iface_("Finished View"), icon_id("finished")
    if not shown:
        row.operator("object.tailor_finished_view", text=label, icon_value=icon)
        return
    row.operator("object.tailor_remove_finished_view", text=label, icon_value=icon, depress=True)
    views, view = finished_ops.finished_views(context.scene), finished_ops.shown_view(context)
    active = _active_piece(context)
    if active is not None and finished_ops.PIECE not in active and finished_ops.is_sewn(context.scene, active):
        # Another garment, which gets a view of its own.
        row.operator("object.tailor_finished_view", text="", icon="ADD")
    elif active is not None and view is not None:
        firm = active.name in finished_ops.firm_pieces(context.scene)
        row.operator("object.tailor_firm_edge", text="", icon_value=icon_id("firm_edge"), depress=firm)
        part = row.row(align=True)
        part.active = view.ppf_finished.thickness > 0.0
        part.prop(active.ppf_tailor, "plies")
    again = row.row(align=True)
    again.alert = bool(finished_ops.view_problem(context.scene, view))       # its tooltip says why
    again.operator("object.tailor_finished_view", text="", icon_value=icon_id("rebuild")).again = True
    if view is None:
        return                      # deleted by hand: there is only its rest to clear
    if len(views) > 1:
        rows = layout.column(align=True)
        for one in views:
            row = rows.row(align=True)
            row.alert = bool(finished_ops.view_problem(context.scene, one))
            row.operator("object.tailor_pick_garment", text="", icon="RADIOBUT_ON" if one == view else "RADIOBUT_OFF",
                         depress=one == view).view = one.name
            row.prop(one, "name", text="")
    look = view.ppf_finished
    row = layout.row(align=True)
    row.prop(look, "smoothness")
    row.prop(look, "thickness")
    row.prop(look, "seam_lines", text="", icon_value=icon_id("seam"), toggle=True)
    row = layout.row(align=True)
    row.active = look.thickness > 0.0
    row.prop(look, "lining", text="", placeholder=iface_("Lining"))
    if look.lining is not None:
        part = row.row(align=True)
        part.alert = not finished_ops.has_facing(view)
        part.prop(look, "facing", text="", icon="GROUP_VERTEX", placeholder=iface_("Facing"))
    row.prop(look, "edge", text="", placeholder=iface_("Edge"))
    layout.prop(look, "handmade", slider=True)
    layout.prop(look, "stitch_dents", slider=True)
    layout.prop(look, "wear", slider=True)
    if wear_ops.missing(view):
        layout.label(text=wear_ops.missing(view), icon="INFO")
    layout.prop(look, "fuzz", slider=True)
    if fuzz_ops.missing(view):
        layout.label(text=fuzz_ops.missing(view), icon="INFO")


def _uncaptured_body(context):
    """Whether a body moves or bends over the timeline and Transfer would
    refuse it for want of a capture, or did for one older than its shape."""
    from ...core.pc2 import static_capture_is_stale
    from ...core.utils import static_mesh_deforms
    from .static_deform_ops import object_has_deformation_cache

    return any(static_mesh_deforms(obj, context, allow_eval=False) and not object_has_deformation_cache(obj)
               or static_capture_is_stale(obj)
               for obj in _bodies(context.scene))


def _far_apart(context, arrays=None):
    """Whether a seam is still open all along, as before the pieces lie on the
    body."""
    state = get_addon_data(context.scene).state
    bodies = _bodies(context.scene)
    if selection.mode(context) != "OBJECT" or not bodies:
        return False
    far = _OPEN * max(max(body.dimensions) for body in bodies)
    arrays = {} if arrays is None else arrays
    return any(row and row.get("gap", 0.0) > far
               for pi, pair in enumerate(state.merge_pairs)
               for row in _info_of(context.scene, pi, pair, _seams_of(pi, pair), arrays)["stats"])


def _has_seams(scene):
    return any(_seams_of(pi, p) for pi, p in enumerate(get_addon_data(scene).state.merge_pairs))


def _next_steps(context, arrays=None):
    """The one thing to press on the way from the sewn pieces to the garment in
    the picture, ``(idname, text, icon)``, and after it the one it may be left
    out for. Empty while the solver works."""
    step = _solver_step(context)
    if step is None:
        return []
    first = None
    if step[0] == "solver.clear_animation":
        if not finished_ops.is_shown(context.scene) and _has_seams(context.scene):
            first = "object.tailor_finished_view", "Finished View", "finished"
    elif step[0] not in ("solver.run", "solver.fetch_remote_data") and _far_apart(context, arrays):
        first = "object.tailor_arrange", "Arrange", "arrange"
    if step[0] in ("solver.run", "solver.fetch_remote_data"):
        # What changed since goes over again.
        return [step, ("solver.transfer", "Transfer", "EXPORT")]
    return [first, step] if first else [step]


def _icon(name):
    return {"icon_value": icon_id(name)} if name in ICON_NAMES else {"icon": name}


def _solver_step(context):
    """The next button of the Solver panel, or None while the solver works."""
    from ...core.client import communicator as com
    from ...core.status import RemoteStatus
    from ..solver import changed_objects, local_animation_blocks_run
    from .bake_ops import unfetched_frame_count

    status = com.info.status
    if _uncaptured_body(context):
        return "solver.recapture_all_deformations", "Capture Body", "REC"
    if com.is_connecting() or com.is_server_launching() or com.is_server_stopping():
        return None
    if not com.is_connected():
        return "ssh.run_command", "Connect", "LINKED"
    if not com.is_server_running():
        return "ssh.start_server", "Start Server", "PLAY"
    if com.busy() or status.in_progress() or com.frames_arriving():
        return None
    if get_addon_data(context.scene).state.start_not_sent:
        return "solver.transfer", "Transfer", "EXPORT"
    if unfetched_frame_count(context.scene):
        return "solver.fetch_remote_data", "Fetch", "IMPORT"
    if local_animation_blocks_run(context):
        return "solver.clear_animation", "Start Over", "LOOP_BACK"
    if (status in (RemoteStatus.READY, RemoteStatus.RESUMABLE, RemoteStatus.SIMULATION_FAILED)
            and not changed_objects(context.scene)):
        return "solver.run", "Simulate", "PLAY"
    return "solver.transfer", "Transfer", "EXPORT"


def _draw_simulate(layout, context, steps):
    """The next step of simulating, as one button of the Solver panel's; what
    the solver is doing while it works; and why it did not start."""
    from ...core.client import communicator as com
    from ...core.status import RemoteStatus
    from ..connection_ops import connect_refusal
    from ..solver_control_ops import run_is_simulating
    from .static_deform_ops import is_capture_running

    if is_capture_running():
        row = layout.row(align=True)
        row.scale_y = 1.3
        row.label(text="Capturing...", icon="REC")
        row.operator("solver.capture_abort", text="", icon="X")
        return
    row = layout.row(align=True)
    row.scale_y = 1.3
    if not steps:
        status = com.info.status
        if com.frames_arriving() and not status.in_progress():
            status = RemoteStatus.FETCHING
        row.label(text=status.value, icon="TIME")
        stop = ("ssh.cancel_connect" if com.is_connecting()
                else "ssh.cancel_start_server" if com.is_server_launching()
                else "solver.terminate" if run_is_simulating()
                else "ssh.abort" if com.busy() and com.info.status.abortable()
                or com.info.status == RemoteStatus.BUILDING else None)
        if stop:
            row.operator(stop, text="", icon="X")
    elif steps[0][0] == "ssh.run_command" and connect_refusal(context) is not None:
        # The address of the solver is not a tailor's setting.
        row.label(text="Set up Backend Communicator", icon="UNLINKED")
    else:
        for (idname, text, icon), word in zip(steps, (True, False)):
            row.operator(idname, text=text if word else "", **_icon(icon))
    error = com.error or com.server_error or com.start_refusal
    if error:
        col = layout.column(align=True)
        col.alert = True
        for i, line in enumerate(textwrap.wrap(error.partition("\n")[0], _ERROR_WIDTH)):
            col.label(text=line, icon="ERROR" if i == 0 else "BLANK1", translate=False)


def _draw_sew_first(layout, context, state):
    """Sew First, pressed in with its frames beside it, and the body that would
    move before they are over."""
    from .overlay import object_update_epoch

    row = layout.row(align=True)
    on = state.sew_first_frames > 0
    row.operator("object.tailor_sew_first", text=iface_("Sew First"), icon_value=icon_id("sew_first"), depress=on)
    if on:
        row.prop(state, "sew_first_frames", text=iface_("Frames"))
        early = sew_first.found(context.scene, object_update_epoch())
        if early:
            row = layout.row()
            row.alert = True
            _chip(row, "warn", iface_("{name} moves at {frame}").format(name=early[0]["object"], frame=early[0]["frame"]))


def _draw_open_seam(layout, state):
    """In red, the widest seam the solver left open; nothing once all are closed."""
    from ...core.client import communicator as com

    left = None if com.start_unanswered else sew_first.open_seam(state, com.response)
    if left is None:
        return
    row = layout.row()
    row.alert = True
    text = iface_("Open {mm} mm at {name}") if left["object"] else iface_("Open {mm} mm")
    _chip(row, "warn", text.format(mm=round(left["mm"]), name=left["object"]))


def _draw_joining(layout, context, state):
    """How many points of the seams that weld once closed have done so, while the
    run goes on; after it, in red, the seams that have points left."""
    from ...core.client import communicator as com
    from ..main_panel import is_simulating

    if com.start_unanswered:
        return
    if is_simulating(com.response):
        found = seam_joins.report(context.scene, com.response)
        if found and found["joined"] < found["stitches"]:
            _chip(layout.row(), "weld_closed", iface_("{joined} of {count} welded").format(
                joined=found["joined"], count=found["stitches"]))
        return
    left = _left_stitched(context, state)
    if left:
        row = layout.row()
        row.alert = True
        names = dict.fromkeys(row["name"] or " / ".join(dict.fromkeys(row["objects"])) for row in left)
        _chip(row, "warn", iface_("Stayed stitched: {names}").format(names=", ".join(names)))


def _draw_fasten(layout, context):
    """Fasten, gray without an active trimming; its place, turn and release once it sits
    on a piece."""
    obj = selection.active_object(context)
    held = obj is not None and fasten_ops.modifier(obj) is not None
    simulated = obj is not None and trim_ops.held(obj) is not None
    row = layout.row(align=True)
    row.operator("object.tailor_fasten", text=iface_("Fasten"), icon_value=icon_id("fasten"), depress=held or simulated)
    if simulated or held and obj.type == "MESH":
        layout.operator("object.tailor_fasten_simulate", text=iface_("Simulate"), icon="PHYSICS", depress=simulated)
    if simulated:
        thread = trim_ops.held(obj).get("thread")
        layout.operator("object.tailor_trim_thread", icon="DRIVER_DISTANCE",
                        text=iface_("Thread: as placed") if thread is None
                        else iface_("Thread: {mm} mm").format(mm=f"{1000.0 * thread:g}"))
    if simulated:
        why = trim_ops.problem(context.scene, obj)
        row = layout.row()
        row.alert = why is not None
        if why is not None:
            _chip(row, "warn", why)
        else:
            row.label(text=iface_("{grams} g").format(grams=f"{trim_ops.described(context.scene, obj)['grams']:g}"))
    if obj is not None and carry_ops.modifier(obj) is not None:
        row.operator("object.tailor_unfasten", text="", icon_value=icon_id("trash"))
        row = layout.row()
        row.label(text=iface_("Follows {name}").format(name=carry_ops.described(obj)["piece"]))
        return
    if not held:
        return
    row.operator("object.tailor_fasten_bend", text="", icon_value=icon_id("fasten_bend"),
                 depress=bool(fasten_ops.setting(obj, "Bend")))
    row.operator("object.tailor_unfasten", text="", icon_value=icon_id("trash"))
    piece = fasten_ops.setting(obj, "Piece")
    row = layout.row(align=True)
    if piece is None:
        row.alert = True
        _chip(row, "warn", iface_("Its piece was deleted"))
        return
    row.prop(*fasten_ops.place_of(obj, "Lift"), text=iface_("Lift"))
    row.prop(*fasten_ops.place_of(obj, "Turn"), text=iface_("Turn"))


def _edges_picked(context):
    """Whether edges of a mesh in Edit Mode are selected."""
    return selection.mode(context) == "EDIT_MESH" and any(
        obj.data.total_edge_sel > 0 for obj in selection.objects_in_mode(context) if obj.type == "MESH")


def _draw_hold(layout, context):
    """Hold, pressed in while the selected edge, or the active piece, is held:
    a second press lets go."""
    if selection.mode(context) == "EDIT_MESH":
        if not _edges_picked(context) or not _bodies(context.scene):
            return
        heavy = sum(len(o.data.edges) for o in selection.objects_in_mode(context) if o.type == "MESH") > _MAX_EDGES_READOUT
        on = not heavy and hold_ops.is_held(context)
    else:
        piece = _active_piece(context)
        if piece is None or not hold_ops.slots(context.scene, piece):
            return
        on = True
    row = layout.row(align=True)
    row.scale_y = 1.4
    row.operator("object.tailor_hold", text=iface_("Hold"), icon_value=icon_id("hold"), depress=on)


def _draw_start_frame(layout, context):
    """Start From This Frame while the active piece shows a solved frame, and
    the way back while it starts from one."""
    piece = _active_piece(context)
    if piece is None:
        return
    col = layout.column(align=True)
    col.scale_y = 1.3
    if start_frame_ops.solved_frame(context.scene) is not None:
        col.operator("object.start_from_frame", text=iface_("Start From This Frame"), icon_value=icon_id("start_here"))
    if start_frame_ops.start_frame_of(piece) is not None:
        col.operator("object.back_to_first_start", text=iface_("Back to the First Start"), icon_value=icon_id("first_start"))


def _draw_edges(layout):
    row = layout.row(align=True)
    row.operator("object.tailor_topstitch", text=iface_("Topstitch"), icon_value=icon_id("topstitch"))
    row.operator("object.tailor_bar_tack", text=iface_("Bar Tack"), icon_value=icon_id("bar_tack"))
    row.operator("object.tailor_buttonhole", text=iface_("Buttonhole"), icon_value=icon_id("buttonhole"))
    row = layout.row(align=True)
    row.operator("object.tailor_turn_edge", text=iface_("Turned Edge"), icon_value=icon_id("turned_edge"))
    row.operator("object.tailor_plain_edge", text="", icon_value=icon_id("trash"))


def _tack_issue_of(scene, tack):
    """Why *tack* cannot be sent, or None, kept for ``_INFO_TTL`` s: finding the
    places reads both pieces whole."""
    key = (tack.object_a_uuid, tack.object_b_uuid, tuple(tack.point_a), tuple(tack.point_b),
           tuple((obj.name, obj.mode, len(obj.data.vertices), len(obj.data.polygons)) if obj is not None and obj.type == "MESH" else None
                 for obj in tack_ops.pieces(tack)))
    now = time.monotonic()
    if _tack_cache.get("key") != key or now - _tack_cache["time"] >= _INFO_TTL:
        _tack_cache.update(key=key, time=now, issue=tack_ops.problem(scene, tack))
    return _tack_cache["issue"]


def _draw_tacks(layout, context, state):
    """The tacks, and the settings of the selected one."""
    row = layout.row(align=True)
    row.operator("object.tailor_tack", text=iface_("Tack"), icon_value=icon_id("tack"))
    if not len(state.tacks):
        return
    row.operator("object.tailor_remove_tack", text="", icon_value=icon_id("trash"))
    layout.template_list("UI_UL_list", "tailor_tacks", state, "tacks", state, "tacks_index", rows=2)
    if not 0 <= state.tacks_index < len(state.tacks):
        return
    tack = state.tacks[state.tacks_index]
    col = layout.column(align=True)
    col.enabled = not seam_ops.write_refusal(context.scene)
    col.prop(tack, "radius")
    col.prop(tack, "distance")
    col.prop(tack, "strength")
    why = _tack_issue_of(context.scene, tack)
    if why is not None:
        row = layout.row()
        row.alert = True
        _chip(row, "warn", why)


_DEFAULT_NAME = re.compile(r"Seam \d+$")


def _seam_label(pair, seam, si, count):
    """The seam's own name, or the pieces it joins while nobody named it."""
    name = str(seam.get("name") or "")
    if name and not _DEFAULT_NAME.match(name):
        return name
    pieces = pair.object_a if pair.object_a_uuid == pair.object_b_uuid else f"{pair.object_a} \u2013 {pair.object_b}"
    # The number first: a narrow sidebar cuts the end.
    return f"{si + 1}  {pieces}" if count > 1 else pieces


def _stayed(pi, si, left):
    """The row of ``seam_joins.report`` for a seam, or None."""
    return next((row for row in left if (row["pair_index"], row["index"]) == (pi, si)), None)


def _stayed_text(row):
    return iface_("{left} of {count} points stayed stitched").format(
        left=sum(row["left"].values()), count=row["stitches"])


def _stayed_tip(row):
    """How many points of a seam did not weld, and why."""
    why = {"open": iface_("{n} did not close"), "unsound": iface_("{n} cannot become one cloth here"),
           "blocked": iface_("{n} have something in between")}
    return ". ".join([_stayed_text(row)] + [why[k].format(n=n) for k, n in row["left"].items() if n])


def _left_stitched(context, state):
    """The seams that were to weld once closed and did not all, once the run has
    solved its last frame: until then the solver goes on trying."""
    from ...core.client import communicator as com
    from ..main_panel import is_simulating, ran_to_its_end

    if com.start_unanswered or is_simulating(com.response) or not ran_to_its_end(com.response):
        return []
    found = seam_joins.report(context.scene, com.response)
    pairs = list(state.merge_pairs)
    return [{**row, "pair_index": -1 if row["pair"] is None else pairs.index(row["pair"])}
            for row in (found["seams"] if found else ())]


def _seam_row(col, pi, si, pair, seam, count, active, stats, stale, sign):
    """One line: the name, how the runs match, remove. What is wrong takes the
    place of the match: a stale seam offers to be rebuilt. *sign*: why the seam
    does not weld as it was asked to, or ""."""
    row = col.row(align=True)
    split = row.split(factor=0.6, align=True)
    failed = stats is not None and "error" in stats
    op = split.operator("object.tailor_activate_seam", text=_seam_label(pair, seam, si, count),
                        icon_value=icon_id("warn" if stale or failed or sign else "seam"), depress=active)
    op.pair_index, op.seam_index, op.note = pi, si, sign
    right = split.row(align=True)
    if stale:
        fix = right.row(align=True)
        fix.alert = True
        fix.operator("object.tailor_rebuild_seams", text="", icon_value=icon_id("rebuild")).pair_index = pi
    elif stats is not None and not failed:
        _ease_chip(right, stats["ease_percent"], stats["ease_level"], stats["ease_taken_up"])
    end = right.row(align=True)
    end.alignment = "RIGHT"
    _seam_op(end, "object.tailor_remove_seam", "trash", pi, si, emboss=False)


def _draw_seams(layout, context, state, arrays):
    col = layout.column(align=True)
    left = _left_stitched(context, state)
    for pi, pair in enumerate(state.merge_pairs):
        seams = _seams_of(pi, pair)
        if not seams:
            continue
        info = _info_of(context.scene, pi, pair, seams, arrays)
        for si, seam in enumerate(seams):
            active = pi == state.merge_pairs_index and si == pair.seams_index
            stayed = _stayed(pi, si, left)
            sign = _stayed_tip(stayed) if stayed else ""
            if seam_joins.waits(context.scene, seam):
                sign = iface_("Turn on Sew First, so that the seams can close")
            _seam_row(col, pi, si, pair, seam, len(seams), active, info["stats"][si], bool(info["problem"]), sign)
            if active:
                box = col.box().column()
                _draw_active_seam(box, context, pi, pair, si, seam, info, stayed)


def _draw_welded(layout, context, pi, si, seam, stayed):
    """When the two edges become one: never, from the start or once closed; and
    what keeps the last from happening."""
    now = "START" if seam.get("welded") else "CLOSED" if seam.get("joins") else "STITCH"
    rest = layout.row(align=True)
    # Each as wide as its word needs.
    for when, icon, word, part in (("STITCH", "seam", iface_("Stitch"), 0.29),
                                   ("START", "weld", iface_("Weld"), 0.34),
                                   ("CLOSED", "weld_closed", iface_("When Closed"), 1.0)):
        split = rest.split(factor=part, align=True)
        cell, rest = split.row(align=True), split.row(align=True) if part < 1.0 else None
        _seam_op(cell, "object.tailor_weld_seam", icon, pi, si, text=word, depress=now == when).when = when
    if seam_joins.waits(context.scene, seam):
        row = layout.row()
        row.alert = True
        row.operator("object.tailor_sew_first", text=iface_("Turn on Sew First"), icon_value=icon_id("warn"))
    elif stayed:
        row = layout.row()
        row.alert = True
        op = row.operator("object.tailor_activate_seam", text=_stayed_text(stayed), icon_value=icon_id("warn"),
                          emboss=False)
        op.pair_index, op.seam_index, op.note = pi, si, _stayed_tip(stayed)


def _draw_fold(layout, pi, si, pair, seam, problem):
    """The angle a welded seam rests at, the button that turns it to the other
    side, and the one that reads it from the pose."""
    from ...mesh_ops.snap_ops import snap_refusal

    row = _lead(layout, "fold", _WORD, iface_("Fold"))
    field = row.row(align=True)
    field.enabled = not snap_refusal()
    field.prop(pair, "seam_fold", text="")
    if seam["fold_angle"]:
        _seam_op(row, "object.tailor_flip_fold", "fold_flip", pi, si)
    _seam_op(row, "object.tailor_fold_from_pose", "fold_pose", pi, si)
    if problem:
        note = layout.row()
        note.alert = True
        note.label(text=problem, icon_value=icon_id("warn"))


def _draw_allowance(layout, pair, seam):
    """How the allowances of the seam lie, how wide they are and on which piece."""
    from ...mesh_ops.snap_ops import snap_refusal

    layout = layout.column(align=True)
    layout.enabled = not snap_refusal()
    _lead(layout, "allowance", 0.42, iface_("Allowance")).prop(pair, "seam_allowance", text="")
    lies = seam.get("allowance")
    if lies:
        sided = lies["kind"] != "open"
        row = layout.split(factor=0.66, align=True) if sided else layout.row()
        row.prop(pair, "seam_allowance_width", text=iface_("Width"))
        if sided:
            row.row(align=True).prop(pair, "seam_allowance_on", expand=True)


def _draw_active_seam(layout, context, pi, pair, si, seam, info, stayed):
    """The settings of the active seam, under its line in the list."""
    stats = info["stats"][si]
    problem = info["problem"] or (stats or {}).get("error", "")
    if problem:
        sub = layout.column()
        sub.alert = True
        sub.label(text=problem, icon_value=icon_id("warn"))
    col = layout.column(align=True)
    known = stats is not None and not problem
    for icon, name, length in (("run_a", pair.object_a, "length_a"), ("run_b", pair.object_b, "length_b")):
        split = col.split(factor=0.68, align=True)
        _chip(split.row(), icon, name)
        split.label(text=f"{stats[length]:.3f}" if known else "")
    row = layout.row(align=True)
    if known:
        _chip(row, "tie", str(stats["ties"]))
    row.prop(pair, "show_stitch", text="", icon_value=icon_id("eye_on" if pair.show_stitch else "eye_off"))
    _seam_op(row, "object.tailor_select_seam", "select", pi, si)
    _seam_op(row, "object.tailor_reverse_seam", "reverse", pi, si)
    _seam_op(row, "object.tailor_rename_seam", "rename", pi, si)
    row.operator("object.tailor_rebuild_seams", text="", icon_value=icon_id("rebuild")).pair_index = pi
    row.operator("object.tailor_remove_pair_seams", text="", icon_value=icon_id("trash")).pair_index = pi
    gap = stats["gap_status"] if known else "ok"
    if gap != "ok":
        word = iface_("Too close") if gap == "too_close" else iface_("Far apart")
        row = _lead(layout, "gap_close" if gap == "too_close" else "gap_far", 0.42, word)
        _seam_op(row, "object.tailor_bring_together", "bring_together", pi, si, text=iface_("Bring together"))
    _draw_welded(layout, context, pi, si, seam, stayed)
    # A seam that is one cloth has no stitch to pull and bends by itself.
    if not seam.get("welded"):
        row = layout.row(align=True)
        if not seam.get("joins"):
            row.prop(pair, "weld", text=iface_("Bends as One"), toggle=True, icon_value=icon_id("bend_one"))
        row.prop(pair, "stitch_stiffness", text=iface_("Stiffness"))
    if pair.weld or seam.get("welded") or seam.get("joins"):
        _draw_fold(layout, pi, si, pair, seam, info["fold"])
    _draw_allowance(layout, pair, seam)
    stride = int(seam.get("stride", 1))
    row = _lead(layout, "stride", _WORD, iface_("Stride"))
    for n in (1, 2, 3, 4):
        op = row.operator("object.tailor_set_stride", text=str(n), depress=stride == n)
        op.pair_index, op.seam_index, op.stride = pi, si, n
    for delta, icon in ((-1, "REMOVE"), (1, "ADD")):
        op = row.operator("object.tailor_step_stride", text="", icon=icon)
        op.pair_index = pi
        op.seam_index = si
        op.delta = delta
    pleated = "at" in seam
    row = _lead(layout, "pleat", _WORD, iface_("Pleats"))
    for value, word in ((False, iface_("Off")), (True, iface_("On"))):
        op = row.operator("object.tailor_set_pleated", text=word, depress=pleated == value)
        op.pair_index, op.seam_index, op.pleated = pi, si, value
    if pleated:
        # A pleated seam is tied where it lies: no ease and no notches.
        return
    mode = str(seam.get("ease", "uniform"))
    power = float(seam.get("ease_power", 2.0))
    row = _lead(layout, "ease_ok", _WORD, iface_("Ease at"))
    if mode != "uniform":
        split = row.split(factor=0.6, align=True)
        grid = split.grid_flow(row_major=True, columns=4, even_columns=True, align=True)
    else:
        grid = row.grid_flow(row_major=True, columns=4, even_columns=True, align=True)
    for key, icon in _EASE_MODES:
        op = grid.operator("object.tailor_set_ease", text="", icon_value=icon_id(icon), depress=mode == key)
        op.pair_index, op.seam_index, op.ease, op.power = pi, si, key, power
    if mode != "uniform":
        pills = split.row(align=True)
        for value in _EASE_POWERS:
            op = pills.operator("object.tailor_set_ease", text=f"{value:g}", depress=abs(power - value) < 1e-6)
            op.pair_index, op.seam_index, op.ease, op.power = pi, si, mode, value
    notches = seam.get("notches", ())
    edit = selection.mode(context) == "EDIT_MESH"
    split = layout.split(factor=_WORD, align=True)
    _chip(split.row(), "notch", iface_("Notches {n}").format(n=len(notches)) if notches else iface_("Notches"))
    row = split.row(align=True)
    if edit:
        _seam_op(row, "object.tailor_add_notch", "notch", pi, si)
    _seam_op(row, "object.tailor_auto_notch", "notch_auto", pi, si)
    if notches:
        _seam_op(row, "object.tailor_clear_notches", "clear", pi, si)
    col = layout.column(align=True)
    for ni, (ia, ib) in enumerate(notches):
        row = col.row(align=True)
        _chip(row, "notch", f"{ia}  \u21c4  {ib}")
        op = row.operator("object.tailor_remove_notch", text="", icon_value=icon_id("clear"), emboss=False)
        op.pair_index, op.seam_index, op.notch_index = pi, si, ni


def _fold_issue_of(obj, count):
    """Why a fold line of *obj* cannot fold, or None, kept for ``_INFO_TTL`` s."""
    key = (obj.name, obj.mode, len(obj.data.vertices), len(obj.data.polygons), count)
    now = time.monotonic()
    if _fold_cache.get("key") != key or now - _fold_cache["time"] >= _INFO_TTL:
        _fold_cache.update(key=key, time=now, issue=fold_ops.fold_issue(obj))
    return _fold_cache["issue"]


def _draw_fold_lines(layout, context, obj, groups):
    """The angle and the button that folds the selected edges, then the fold
    lines of the active piece, a row for each angle."""
    state = get_addon_data(context.scene).state
    if obj.mode == "EDIT" and obj.data.total_edge_sel > 0:
        row = _lead(layout, "fold", _WORD, iface_("Angle"))
        row.prop(state, "fold_line_angle", text="")
        row.operator("object.tailor_set_fold_lines", text=iface_("Fold"), icon_value=icon_id("fold"))
    col = layout.column(align=True)
    for angle, edges in groups:
        row = col.row(align=True)
        _chip(row.row(), "fold", iface_("{angle}  {count} edges").format(angle=f"{angle:g}\u00b0", count=len(edges)))
        for idname, icon in (("flip", "fold_flip"), ("select", "select"), ("remove", "trash")):
            row.operator(f"object.tailor_{idname}_fold_lines", text="", icon_value=icon_id(icon)).angle = angle
    problem = _fold_issue_of(obj, sum(len(edges) for _, edges in groups)) if groups else None
    if problem:
        note = layout.row()
        note.alert = True
        note.label(text=problem, icon_value=icon_id("warn"))


def _draw_panel(layout, context):
    state = get_addon_data(context.scene).state
    pieces = _members(context.scene, "SHELL")
    _draw_start(layout, context, pieces)
    _draw_sew(layout, context, pieces)
    if selection.mode(context) == "EDIT_MESH":
        header, body = layout.panel("tailor_sew", default_closed=False)
        header.label(text="Sew", icon_value=icon_id("sew"))
        if body is not None:
            _draw_step_strip(body, context)
    n = sum(len(_seams_of(pi, p)) for pi, p in enumerate(state.merge_pairs))
    # What is the next step already is not offered twice.
    # One piece alone, such as a flag, is ready without a seam.
    arrays = {}  # the pieces read for the seams, for this redraw only
    steps = _next_steps(context, arrays) if n or pieces == 1 else []
    first = steps[0][0] if steps else ""
    if pieces and n and selection.mode(context) == "OBJECT" and first != "object.tailor_arrange":
        _draw_arrange(layout)
    if pieces:
        _draw_check(layout, context)
    # A baked garment has no seams left, and its view must still turn off.
    shown = finished_ops.is_shown(context.scene)
    if (n or shown) and first != "object.tailor_finished_view":
        _draw_finished(layout, context, shown)
    if (pieces or shown) and selection.mode(context) == "OBJECT":
        _draw_fasten(layout, context)
    if pieces:
        _draw_hold(layout, context)
    if pieces and _edges_picked(context):      # all of them take selected edges
        _draw_edges(layout)
    if len(state.tacks) or (pieces > 1 and selection.mode(context) == "OBJECT"):
        _draw_tacks(layout, context, state)
    if n:
        _draw_sew_first(layout, context, state)
    if n or pieces == 1:
        _draw_simulate(layout, context, steps)
    if pieces:
        _draw_start_frame(layout, context)
    if n:
        _draw_open_seam(layout, state)
        _draw_joining(layout, context, state)
        header, body = layout.panel("tailor_seams", default_closed=False)
        header.label(text=iface_("Seams {n}").format(n=n), icon_value=icon_id("seam"))
        if body is not None:
            _draw_seams(body, context, state, arrays)
    piece = fold_ops.fold_piece(context)
    editing = piece is not None and piece.mode == "EDIT"
    large = editing and len(piece.data.edges) > _MAX_EDGES_READOUT
    groups = [] if large or piece is None else fold_ops.groups_of(piece)
    # The edges to fold are picked in Edit Mode; else only the folds there are.
    if groups or (editing and _edges_picked(context)):
        header, body = layout.panel("tailor_fold_lines", default_closed=False)
        header.label(text=iface_("Fold Lines {n}").format(n=sum(len(e) for _, e in groups)) if groups
                     else "Fold Lines", icon_value=icon_id("fold"))
        if body is not None:
            _draw_fold_lines(body, context, piece, groups)


# [feature] panel:TAILOR_PT_Tailor
class TAILOR_PT_Tailor(Panel):
    bl_label = "Tailor"
    bl_idname = "TAILOR_PT_Tailor"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = get_category_name()
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return has_addon_data(context.scene)

    def draw(self, context):
        # Draws read meshes in Edit Mode without redrawing themselves.
        # Each seam asks for the groups of its two pieces, several times over.
        with edit_sync.drawing(), member_index():
            _draw_panel(self.layout, context)


class _TailorWrite:
    """The poll of a panel operator that changes seams: grey, as the other seam
    buttons are, while a job reads or moves the meshes."""

    @classmethod
    def poll(cls, context):
        from ...mesh_ops.snap_ops import _frame_job_running

        return not _frame_job_running(cls)


def _group_for(scene, pieces, object_type):
    """The active group of *object_type* new members go to, or None: the one
    that holds one of *pieces* already, else the one last worked on, else the
    first."""
    from ...core.uuid_registry import get_object_uuid

    groups = [g for g in iterate_active_object_groups(scene) if g.object_type == object_type]
    if not groups:
        return None
    uuids = {get_object_uuid(o) for o in pieces} - {""}
    last = get_addon_data(scene).state.current_group_uuid
    return min(groups, key=lambda g: (
        not any(a.uuid in uuids for a in g.assigned_objects), g.uuid != last))


def _leave_other_groups(scene, pieces, group):
    """Take *pieces* out of every other group, as Remove Object does."""
    from ...core.uuid_registry import get_object_uuid
    from .group_ops import remove_assigned_object

    uuids = {get_object_uuid(o) for o in pieces} - {""}
    for other in iterate_active_object_groups(scene):
        if other == group:
            continue
        for index in reversed(range(len(other.assigned_objects))):
            if other.assigned_objects[index].uuid in uuids:
                remove_assigned_object(other, index)


class _MakeMembers(_TailorWrite):
    """One press for what the group panel does in several: the group (made when
    there is none), its Type, the selection added to it."""

    bl_options = {"REGISTER", "UNDO"}

    object_type = ""
    group_name = ""

    @classmethod
    def _nothing_selected(cls):
        raise NotImplementedError

    @classmethod
    def poll(cls, context):
        from ...mesh_ops.cleaning_ops import poll_mesh_edit

        # The selection leaves its other groups, which drops what was solved
        # there: every job that reads the meshes or the caches keeps it out.
        if not super().poll(context) or not poll_mesh_edit(cls):
            return False
        if not any(o.type == "MESH" for o in selected_objects(context)):
            cls.poll_message_set(cls._nothing_selected())
            return False
        return True

    def _joined(self, group, pieces, made):
        """*pieces* are in *group* now, which was *made* for them or was there."""

    def execute(self, context):
        from ...core.utils import assignment_refusal
        from ...models.groups import get_active_group_by_uuid, get_group_slot_index
        from .group_ops import assignment_refusal_text

        scene = context.scene
        state = get_addon_data(scene).state
        pieces = []
        for obj in selected_objects(context):
            if obj.type != "MESH":
                continue
            refusal = assignment_refusal(obj, self.object_type)
            if obj.library is not None:
                # [feature] msg:_MakeMembers.object_is_library_linked_and_cannot
                self.report({"ERROR"}, iface_(
                    "Object '{name}' is library-linked and cannot be assigned").format(name=obj.name))
            elif refusal is not None:
                self.report({"ERROR"}, assignment_refusal_text(obj, refusal))
            else:
                pieces.append(obj)
        if not pieces:
            return {"CANCELLED"}
        group = _group_for(scene, pieces, self.object_type)
        made = group is None
        if made:
            if bpy.ops.object.create_group() != {"FINISHED"}:
                # [feature] msg:_MakeMembers.maximum_number_of_groups_reached
                self.report({"ERROR"}, iface_("Maximum number of groups reached"))
                return {"CANCELLED"}
            group = get_active_group_by_uuid(scene, state.current_group_uuid)
            group.object_type = self.object_type
            if all(g.name != self.group_name for g in iterate_active_object_groups(scene)):
                group.name = self.group_name
        _leave_other_groups(scene, pieces, group)
        state.current_group_uuid = group.uuid
        with context.temp_override(selected_objects=pieces):
            bpy.ops.object.add_objects_to_group(group_index=get_group_slot_index(scene, group.uuid))
        self._joined(group, pieces, made)
        return {"FINISHED"}


# [node] group, action.make_cloth
# [feature] op:object.tailor_make_cloth
@refuse_when_unavailable
class OBJECT_OT_TailorMakeCloth(_MakeMembers, Operator):
    bl_idname = "object.tailor_make_cloth"
    bl_label = "Make Cloth"
    bl_description = tip_("Add the selected flat pieces to the cloth, ready to sew")

    object_type = "SHELL"
    group_name = "Cloth"
    # The fabric a new cloth starts with, and the one that needs no threads.
    woven, plain = "Cotton Poplin", "Cotton"

    def _joined(self, group, pieces, made):
        from ...core.material_presets import apply_material_preset, preset_of
        from ...core.pattern import lay_threads
        from ...core.uuid_registry import get_object_uuid

        entries = {a.uuid: a for a in group.assigned_objects}
        cuts = [lay_threads(obj, entries[get_object_uuid(obj)]) for obj in pieces
                if get_object_uuid(obj) in entries]
        missing = [cut.why for cut in cuts if cut.state == "not_flat"]
        if made:
            apply_material_preset(self.plain if missing else self.woven, group)
        if not missing:
            return
        if not made and preset_of(group) == self.woven:
            apply_material_preset(self.plain, group)
        elif not made:
            return
        # [feature] msg:OBJECT_OT_TailorMakeCloth.so_the_fabric_is_cotton_for
        told(self).report({"WARNING"}, iface_(
            "{why}, so the fabric is Cotton. For Cotton Poplin, unwrap it and choose it again"
        ).format(why=missing[0]))

    @classmethod
    def _nothing_selected(cls):
        return iface_("Select the flat pieces first")


# [node] group, action.make_body
# [feature] op:object.tailor_make_body
@refuse_when_unavailable
class OBJECT_OT_TailorMakeBody(_MakeMembers, Operator):
    bl_idname = "object.tailor_make_body"
    bl_label = "Make Body"
    bl_description = tip_("Add the selected figure to the body the cloth lies on")

    object_type = "STATIC"
    group_name = "Body"

    @classmethod
    def _nothing_selected(cls):
        return iface_("Select the figure first")


# [node] action.select_seam
# [feature] op:object.tailor_activate_seam
class OBJECT_OT_TailorActivateSeam(Operator):
    bl_idname = "object.tailor_activate_seam"
    bl_label = "Activate Seam"
    bl_description = tip_("Make this seam the one the panel edits")
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    # [feature] prop:OBJECT_OT_TailorActivateSeam.pair_index
    pair_index: IntProperty(default=0)  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorActivateSeam.seam_index
    seam_index: IntProperty(default=0)  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorActivateSeam.note
    note: StringProperty(default="", options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    @classmethod
    def description(cls, context, properties):
        return properties.note or cls.bl_description

    def execute(self, context):
        state = get_addon_data(context.scene).state
        if not (0 <= self.pair_index < len(state.merge_pairs)):
            return {"CANCELLED"}
        state.merge_pairs_index = self.pair_index
        state.merge_pairs[self.pair_index].seams_index = self.seam_index
        return {"FINISHED"}


# [node] seam.stride
# [feature] op:object.tailor_step_stride
@refuse_when_unavailable
class OBJECT_OT_TailorStepStride(_TailorWrite, Operator):
    bl_idname = "object.tailor_step_stride"
    bl_label = "Seam Stride"
    bl_description = tip_("Tie every n-th vertex of side A: a larger stride gives fewer, longer-spaced ties")
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    # [feature] prop:OBJECT_OT_TailorStepStride.pair_index
    pair_index: IntProperty(default=0)  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorStepStride.seam_index
    seam_index: IntProperty(default=0)  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorStepStride.delta
    delta: IntProperty(default=1)  # pyright: ignore

    def execute(self, context):
        from ...mesh_ops import seam_ops

        state = get_addon_data(context.scene).state
        if not (0 <= self.pair_index < len(state.merge_pairs)):
            return {"CANCELLED"}
        pair = state.merge_pairs[self.pair_index]
        seams = seam_ops.read_seams(pair)
        if not (0 <= self.seam_index < len(seams)):
            return {"CANCELLED"}
        stride = max(1, int(seams[self.seam_index].get("stride", 1)) + self.delta)
        return _update(self, context, pair, stride=stride)


# [node] scene_settings.sew_first_frames
# [feature] op:object.tailor_sew_first
@refuse_when_unavailable
class OBJECT_OT_TailorSewFirst(_TailorWrite, Operator):
    bl_idname = "object.tailor_sew_first"
    bl_label = "Sew First"
    bl_description = tip_(
        "Draw the seams together first, for a second, while the cloth keeps still. Gravity, wind and force "
        "fields come in after that, and their keyframes stay as they are. Press again to turn it off")
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    def execute(self, context):
        state = get_addon_data(context.scene).state
        state.sew_first_frames = 0 if state.sew_first_frames else sew_first.one_second(state)
        return {"FINISHED"}


def _target(op, context):
    """``(pair, seams)`` the operator names, or None."""
    from ...mesh_ops import seam_ops

    state = get_addon_data(context.scene).state
    if not (0 <= op.pair_index < len(state.merge_pairs)):
        return None
    pair = state.merge_pairs[op.pair_index]
    seams = seam_ops.read_seams(pair)
    if not (0 <= op.seam_index < len(seams)):
        return None
    return pair, seams


def _update(op, context, pair, **changes):
    from ...mesh_ops import seam_ops

    try:
        seam_ops.update_seam(context.scene, pair, op.seam_index, **changes)
    except ValueError as exc:
        op.report({"ERROR"}, str(exc))
        return {"CANCELLED"}
    return {"FINISHED"}


# [node] seam.stride
# [feature] op:object.tailor_set_stride
@refuse_when_unavailable
class OBJECT_OT_TailorSetStride(_TailorWrite, Operator):
    bl_idname = "object.tailor_set_stride"
    bl_label = "Set Seam Stride"
    bl_description = tip_("Tie every n-th vertex of side A. 1 ties every vertex; the ends are always tied")
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    # [feature] prop:OBJECT_OT_TailorSetStride.pair_index
    pair_index: IntProperty(default=0)  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorSetStride.seam_index
    seam_index: IntProperty(default=0)  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorSetStride.stride
    stride: IntProperty(default=1, min=1)  # pyright: ignore

    def execute(self, context):
        found = _target(self, context)
        if found is None:
            return {"CANCELLED"}
        return _update(self, context, found[0], stride=self.stride)


# [node] seam.name
# [feature] op:object.tailor_rename_seam
@refuse_when_unavailable
class OBJECT_OT_TailorRenameSeam(_TailorWrite, Operator):
    bl_idname = "object.tailor_rename_seam"
    bl_label = "Rename Seam"
    bl_description = tip_("Give the seam a name that is easy to find in the list")
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    # [feature] prop:OBJECT_OT_TailorRenameSeam.pair_index
    pair_index: IntProperty(default=0)  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorRenameSeam.seam_index
    seam_index: IntProperty(default=0)  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorRenameSeam.name
    name: StringProperty(name="Name", default="")  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorRenameSeam.opened_for
    opened_for: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    def _key(self, found):
        pair, seams = found
        return f"{pair.object_a_uuid}:{pair.object_b_uuid}:{self.seam_index}:{seams[self.seam_index].get('name', '')}"

    def invoke(self, context, event):
        found = _target(self, context)
        if found is None:
            return {"CANCELLED"}
        self.name = str(found[1][self.seam_index].get("name", ""))
        self.opened_for = self._key(found)
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        found = _target(self, context)
        if found is None or not self.name.strip():
            return {"CANCELLED"}
        if dialog_target_changed(self, self._key(found)):
            return {"CANCELLED"}
        return _update(self, context, found[0], name=self.name.strip())


# [node] seam.notches
# [feature] op:object.tailor_remove_notch
@refuse_when_unavailable
class OBJECT_OT_TailorRemoveNotch(_TailorWrite, Operator):
    bl_idname = "object.tailor_remove_notch"
    bl_label = "Remove Notch"
    bl_description = tip_("Remove this notch; the seam is matched between the notches that stay")
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    # [feature] prop:OBJECT_OT_TailorRemoveNotch.pair_index
    pair_index: IntProperty(default=0)  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorRemoveNotch.seam_index
    seam_index: IntProperty(default=0)  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorRemoveNotch.notch_index
    notch_index: IntProperty(default=0, min=0)  # pyright: ignore

    def execute(self, context):
        found = _target(self, context)
        if found is None:
            return {"CANCELLED"}
        notches = list(found[1][self.seam_index].get("notches", ()))
        if not (0 <= self.notch_index < len(notches)):
            return {"CANCELLED"}
        del notches[self.notch_index]
        return _update(self, context, found[0], notches=notches)


# [node] seam
# [feature] op:object.tailor_remove_pair_seams
@refuse_when_unavailable
class OBJECT_OT_TailorRemovePairSeams(_TailorWrite, Operator):
    bl_idname = "object.tailor_remove_pair_seams"
    bl_label = "Remove All Seams of the Pair"
    bl_description = tip_("Remove every seam between these two pieces. The pieces stay where they are; Undo brings the seams back")
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    # [feature] prop:OBJECT_OT_TailorRemovePairSeams.pair_index
    pair_index: IntProperty(default=0)  # pyright: ignore

    def execute(self, context):
        from ...mesh_ops import seam_ops

        state = get_addon_data(context.scene).state
        if not (0 <= self.pair_index < len(state.merge_pairs)):
            return {"CANCELLED"}
        pair = state.merge_pairs[self.pair_index]
        try:
            for si in reversed(range(len(seam_ops.read_seams(pair)))):
                seam_ops.remove_seam(context.scene, pair, si)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


classes = (
    OBJECT_OT_TailorMakeCloth,
    OBJECT_OT_TailorMakeBody,
    OBJECT_OT_TailorActivateSeam,
    OBJECT_OT_TailorSewFirst,
    OBJECT_OT_TailorStepStride,
    OBJECT_OT_TailorSetStride,
    OBJECT_OT_TailorRenameSeam,
    OBJECT_OT_TailorRemoveNotch,
    OBJECT_OT_TailorRemovePairSeams,
    TAILOR_PT_Tailor,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    _seam_cache.clear()
    _info_cache.clear()
    _fold_cache.clear()
    _tack_cache.clear()
    _runs_cache.clear()
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
