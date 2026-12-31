# File: addon_host_tests/_state_smells_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Smells check-no-fallback.py does not look for, in the add-on's own code
# (not the debug rig):
#
#   1. A mutable default argument (def f(x=[])): one object shared by every
#      call, so a tool call leaves its arguments behind for the next.
#   2. A bare open() that is not the context expression of a `with`: a handle
#      that stays open when the next line raises, which on Windows also keeps
#      the file from being replaced or deleted. The few that hand the handle to
#      a child process or a registry are named below with the reason.
#   3. A module-level dict, list or set: state that lives as long as Blender
#      does and so outlives a file load, an undo, a scene switch, an object
#      rename or delete and an add-on reload unless something drops it. Every
#      one is named below with how it is kept true; a new one fails until its
#      author has written down which of those events can make it stale.
#
#   python -m pytest addon_host_tests/_state_smells_.py

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADDON = ROOT / "blender_addon"
SKIP_DIRS = {"debug", "__pycache__"}


def _sources():
    for path in sorted(ADDON.rglob("*.py")):
        rel = path.relative_to(ADDON)
        if rel.parts[0] in SKIP_DIRS:
            continue
        yield rel.as_posix(), ast.parse(path.read_text(encoding="utf-8"))


_MUTABLE_CALLS = {"list", "dict", "set", "bytearray", "deque", "defaultdict",
                  "OrderedDict", "Counter"}


def _is_mutable_literal(node) -> bool:
    if isinstance(node, (ast.List, ast.Dict, ast.Set, ast.ListComp,
                         ast.DictComp, ast.SetComp)):
        return True
    if isinstance(node, ast.Call):
        func = node.func
        name = func.id if isinstance(func, ast.Name) else (
            func.attr if isinstance(func, ast.Attribute) else "")
        return name in _MUTABLE_CALLS
    return False


def test_no_mutable_default_argument():
    found = []
    for rel, tree in _sources():
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.Lambda)):
                defaults = list(node.args.defaults) + [
                    d for d in node.args.kw_defaults if d is not None]
                for default in defaults:
                    if _is_mutable_literal(default):
                        found.append(f"{rel}:{default.lineno}")
    assert not found, (
        "mutable default argument (one object shared by every call): "
        + ", ".join(found)
    )


# (file, function) -> why the handle is not closed by a `with` in that function.
OPEN_WITHOUT_WITH = {
    ("core/pc2.py", "StagedCapture.steps"):
        "written a frame a step; discard() closes it when the capture ends early",
    ("core/unsaved_dir.py", "_lock"):
        "holds the folder's lock, so it stays open as long as the process runs",
    ("core/backends.py", "_open_shared_for_read"):
        "returns the handle to a caller that reads and closes it",
    ("core/cache_files.py", "writer"):
        "the registry keeps the handle open for the run and release() closes it",
    ("core/connection.py", "spawn_win_native_server"):
        "closed in the finally of the same function once the child holds it",
    ("core/connection.py", "spawn_mac_native_server"):
        "closed in the finally of the same function once the child holds it",
    ("core/connection.py", "spawn_linux_native_server"):
        "closed in the finally of the same function once the child holds it",
    ("core/shell_untangle.py", "Run.start"):
        "the child's log; closed in the finally of the same function once the child holds it",
}


def _open_calls_outside_with(tree):
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    out = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "open"):
            continue
        parent = parents.get(node)
        if isinstance(parent, ast.withitem):
            continue
        func = parent
        while func is not None and not isinstance(
                func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func = parents.get(func)
        # A class's method is named Class.method in the table.
        name = func.name if func is not None else "<module>"
        owner = parents.get(func) if func is not None else None
        if isinstance(owner, ast.ClassDef):
            name = f"{owner.name}.{name}"
        out.append((name, node.lineno))
    return out


def test_open_is_closed_by_with_or_named():
    seen = set()
    found = []
    for rel, tree in _sources():
        for name, line in _open_calls_outside_with(tree):
            seen.add((rel, name))
            if (rel, name) not in OPEN_WITHOUT_WITH:
                found.append(f"{rel}:{line} in {name}")
    assert not found, (
        "open() outside a `with`, a handle left open when a later line raises "
        "(and on Windows a file that cannot then be replaced or deleted): "
        + ", ".join(found)
    )
    stale = sorted(set(OPEN_WITHOUT_WITH) - seen)
    assert not stale, f"OPEN_WITHOUT_WITH names code that is gone: {stale}"


# file -> {name: how it is kept true}. Reviewed pass 39. "load" = dropped or
# re-validated against the live data when a file is loaded or an edit is
# undone; "hit" = every read re-checks the entry against Blender's own data
# (object session uid, counts, file stat) so a stale entry is never returned;
# "bounded" = its keys come from a fixed set; "log-once" = only decides whether
# a message is printed again.
MODULE_STATE = {
    "core/compat/__init__.py": {
        "_migrated_scene_uids": "scenes already carried forward; a load, an undo and a redo forget them",
    },
    "core/example_catalog.py": {
        "_parsed": "each script's entry under the digest of its bytes, which "
                   "are read again on every call",
    },
    "core/solved_frames.py": {
        "_last": "each project's count under the hashes of its upload, so a file "
                 "load, undo or scene switch reads only its own upload's; a "
                 "NO_DATA answer drops it and a reload forgets it",
    },
    "core/material_presets.py": {
        "_names": "the property names of a group class, fixed while it is "
                  "registered; a reload brings a new class and a new module",
    },
    "ui/dynamics/nozzle_view.py": {
        "_draw_handle": "the viewport draw handler: register sets it and unregister removes it",
    },
    "mcp/tool_steps.py": {
        "_handed": "the work of the press being made: set just before it, taken by it, and empty when the press is over",
    },
    "core/start_check.py": {
        "last_report": "each run of the operator writes it before the tool that pressed it reads it",
    },
    "core/edit_sync.py": {
        "_synced": "answers only while no edit was counted since; an undo, a redo and a file load count one, and a load clears it",
        "_edits": "a count that only grows, of edits, undos, redos and file loads",
        "_touches": "a count that only grows, of the edits and of every other update of a mesh",
        "_drawing": "depth of the draws running, restored by the context manager that raised it",
        "_own": "true only inside the evaluation of a draw's own sync, reset in a finally",
        "_done": "the meshes synced inside once(), None outside it: set and dropped by that context manager, "
                 "within one press",
    },
    "core/client.py": {
        "_heal_logged": "log-once, bounded by object names",
    },
    "core/fluid_cache.py": {
        "_read": "keyed on the folder and a counter every change of the files "
                 "bumps, a file load among them; at most three entries",
        "_listing": "one entry, keyed like _read",
        "_placed": "one number a frame, read only beside the counter of clears, "
                   "which a load bumps",
        "_signatures": "one entry, keyed like _read",
        "_extents": "one entry, keyed on the folder and the counter a load, a "
                    "clear and a cut bump",
    },
    "core/op_reports.py": {"_listening": "one entry per open hearing() block, popped when it leaves, raising or not"},
    "core/deferred.py": {"_pending": "one-shot timers of the interface; each removes itself when it runs, cancel_all on unregister and a load drops the rest"},
    "core/encode_progress.py": {"_state": "one writer (the staged operator); end() on finish, cancel and every failure"},
    "core/facade.py": {"_last_tick_status": "one-slot memo of the last status, compared not trusted", "_last_watch": "one-slot timestamp"},
    "core/cache_files.py": {
        "_open": "handles of the cache files this run writes; release_all on unregister and file load",
        "_names": "the spelling each handle in _open was opened under; popped and cleared with it",
        "_unread": "cleared with _open",
        "_reading": "a stack, balanced by its context manager",
    },
    "core/fluid_sim.py": {"_PARTS": "cleared on load"},
    "core/force_field.py": {
        "NOT_YET": "constant sentinel",
        "_RECORDS": "dropped for objects that no longer exist on each pass; cleared on file load",
        "_ENCODED": "dropped for stale objects; cleared on load",
        "_REPORT": "cleared on load",
        "_PARTS": "cleared on load",
        "_check_state": "one script check at a time; a ticket number drops an answer that is no longer the latest",
    },
    "core/gpu_devices.py": {"_devices": "replaced whole by every probe and cleared on disconnect"},
    "core/hair_curves.py": {"_boundary_memo": "cleared on load; entry dropped when its object changes"},
    "core/pc2.py": {
        "_capture_records": "dropped with the cache it describes (unload/clear)",
        "_real_frames": "cleared on load and per object",
        "_dropped_files": "cleared with _moved_files on load",
        "_moved_files": "cleared on load",
        "_dropped_curve_poses": "cleared on load; matched against the object's drop stamp after an undo",
        "_curve_cache": "cleared on load, per key on unload",
        "_curve_cache_stat": "cleared with _curve_cache",
        "_handles_freed": "cleared on load",
        "_saved_handle_types": "cleared on load",
        "_curve_handler_error_reported": "log-once",
        "_stale_static": "dropped with the capture it is of (written again, unloaded, a file load)",
        "_static_deform_cache": "per key unload; reloaded from the file on load",
        "_pin_anim_cache": "per key unload; reloaded from the file on load",
        "_capture_carry": "a stack pushed and popped around one Save As",
        "_render_job": "one Render Animation at a time; reset when it starts",
    },
    "core/remote_builds.py": {"_builds": "replaced whole by every probe; reset on disconnect"},
    "core/timer_failures.py": {"_failures": "keyed by timer step name, a fixed set"},
    "core/uuid_registry.py": {
        "_cache": "hit: validated against the object's stored uuid on every read; cleared on load",
        "_prev_names": "pruned for deleted objects on every tick; cleared on load",
        "_read_watermark": "one slot, set by every load_post",
        "_edited_members": "object uuids waiting for their pin hashes; drained by the settle timer, cleared on load",
        "_hash_pass": "the pin hash read under way: given up on an edit, undo or redo of what it reads, dropped on load and unregister",
        "_duplicate_detected": "one flag, set by the depsgraph pass and cleared by the redraw it asks for",
        "_settled_key": "one slot compared with the data key; a difference reruns the settle pass",
    },
    "mcp/blender_handlers.py": {
        "_PENDING_CURVE_BUILDERS": "emptied by a file load, undo and redo; entry checked against the curve's session uid",
        "_DROPPED_CURVE_BUILDERS": "names only, so the next call can say why; cleared when the name is built again",
    },
    "mcp/handlers/dyn_params.py": {
        "removals": "only compared with the count a solver.param.dyn builder read "
                    "when it was made, so no file, undo or scene change makes it stale",
    },
    "mcp/decorators.py": {"_handler_registry": "filled once at import, one entry per tool"},
    "mcp/sessions.py": {"_sessions": "capped and expired by sessions.py itself, under _sessions_lock"},
    "mcp/subscriptions.py": {"_subscriptions": "under _lock; emptied when the server stops"},
    "mcp/task_system.py": {
        "_mcp_task_queue": "under _mcp_lock",
        "_mcp_results": "under _mcp_lock; popped by the reader, cancel and orphan",
        "_mcp_running": "under _mcp_lock",
        "_cancelled_tasks": "dropped when the task finishes",
        "_orphaned_tasks": "dropped when the task finishes",
        "_stoppers": "dropped when the task finishes",
    },
    "mesh_ops/stitch_line_ops.py": {
        "drawing": "the path of the running draw operator; cleared when it ends, on load and on unregister",
    },
    "mesh_ops/cleaning_ops.py": {"_scan_cache": "hit: session uid and counts re-checked on every read; a scan prunes the reports of deleted objects"},
    "models/console.py": {"_windows_probes": "keyed by the log path asked about, with its own age"},
    "ops/zozo_contact_solver.py": {"_generated_classes": "filled at register, emptied at unregister"},
    "ui/debug_ops.py": {
        "debug_results": "the debug panel's own last answers, overwritten by each run",
        "_render_anim_state": "one Render Animation at a time; reset when it starts",
        "_render_anim_last": "one slot, overwritten by each run",
    },
    "ui/dynamics/bake_ops.py": {"_bake_job": "one job at a time, reset when it ends"},
    "ui/dynamics/pin_capture_ops.py": {"_capture_job": "one job at a time, reset when it ends"},
    "ui/dynamics/static_deform_ops.py": {"_capture_job": "one job at a time, reset when it ends"},
    "ui/dynamics/job_outcomes.py": {"last_outcomes": "popped when a job starts; cleared on load"},
    "ui/dynamics/flow_picture.py": {
        "_before": "one entry a 3D view, popped when it goes back; cleared on load. "
                   "An undo and a scene switch leave the views as they are",
    },
    "ui/dynamics/overlay.py": {
        "_point_batch_cache": "keyed by overlay name (a fixed set), rebuilt when the point list or the clip matrix changes",
        "_overlay_cache": "versioned: a changed scene key, frame or history epoch rebuilds it",
        "_history_epoch": "one counter, bumped by every undo and redo",
        "_object_update_epoch": "one counter, bumped by every object update",
        "_batch": "depth and ask flag of the batched_overlays blocks open; back to [0, False] when the outermost ends, also on an exception",
    },
    "ui/dynamics/fluid_grid_preview.py": {
        "_changed": "the objects changed since the meshes were read, filled by every change of an object while meshes are kept; dropped on undo, redo and file load",
        "_meshes": "one slot keyed by the scene, frame and objects, each object read again once it is in _changed; dropped on undo, redo and file load",
        "_answer": "one slot keyed by the settings and the key of _meshes; dropped on undo, redo and file load",
    },
    "core/girth.py": {"_ways": "hit: keyed by a digest of the body, the opening, its length and the step, so no load, undo or edit can make it wrong; bounded"},
    "mesh_ops/fasten_ops.py": {"_read": "one slot: what one call that lays stitches read of each piece, None outside it"},
    "mesh_ops/finished_ops.py": {"_built": "what each node group of a view was built from and a digest of it, compared on every use; those of groups that are gone go at the next press", "_settable": "the settings a kind of node has, one short list per kind", "_made": "hit: keyed by object and what is made, and compared with a digest of all it is made of on every read; a few entries per piece"},
    "mesh_ops/wear_ops.py": {"_last_measured": "hit: keyed by a digest of the frame files, the seam points, the cut cloth and the places of the pieces, so no load, undo or edit can make it wrong; bounded"},
    "core/pattern.py": {"_read": "hit: keyed by object and UV map name, compared with a digest of the UVs, the vertex count, the triangles and the scale on every read; bounded"},
    "core/stitch_cache.py": {
        "_entries": "answers only for the stored string it was parsed from; retained to live pairs by the overlay build, cleared on file load",
    },
    "ui/dynamics/overlay_geometry/pins.py": {
        "_geometry_epochs": "geometry updates Blender reported, by session_uid; forget_memberships() on undo, redo and file load",
        "_object_dots": "each pinned object's dots with what they were made from; replaced by every build, forget_memberships() on undo, redo and file load",
        "_object_epochs": "moves and new shapes Blender reported, by session_uid; forget_memberships() on undo, redo and file load",
    },
    "ui/dynamics/overlay_geometry/force_field.py": {
        "_preview_errors": "cleared on every rebuild",
        "_script_memo": "keyed by the script text, its digest and the time",
    },
    "ui/dynamics/tailor_panel.py": {"_seam_cache": "hit: keyed by pair index and compared with the stored seams string on every read", "_info_cache": "hit: keyed by pair index, compared with the seams string and the stitch length, and dropped after a few seconds so moved pieces show", "_fold_cache": "hit: compared with the piece, its mode and its element counts, and dropped after a few seconds", "_tack_cache": "hit: compared with the tack's places and its pieces' names, modes and element counts, and dropped after a few seconds", "_runs_cache": "hit: compared with the count of mesh updates and with each piece's selection counts, placement, pattern and UV map"},
    "core/sew_first.py": {"_found": "hit: compared with the scene's session uid, the count of object updates, the frames sewn and each body's capture and operations; it holds names and frame numbers only"},
    "mesh_ops/hold_ops.py": {"_found": "hit: compared with the scene's session uid and the count of object updates, which a load and an undo both change; its objects are looked up by name again on every read"},
    "core/edit_record.py": {"_digests": "keyed by object and its edit count; cleared by undo, redo and load"},
    "mesh_ops/arrange_ops.py": {"last": "what the last Arrange came to; emptied by each run and by the tool that presses it"},
    "mesh_ops/flatten_ops.py": {"last_flattened": "what the last Flatten to Pattern came to; emptied by each run and by the tool that presses it"},
    "mesh_ops/seam_ops.py": {"last_brought": "what the last Bring Together came to; emptied by each run and by the tool that presses it"},
    "mesh_ops/highlight.py": {"_live": "the outlines of the one tool that waits for a click; hidden when it ends, also when a file load or the add-on ends it"},
    "ui/dynamics/tailor_mode.py": {"_live": "one running Tailor mode at a time; its draw handles and session are reset when the mode ends"},
    "ui/dynamics/panels.py": {"_stitch_cache": "hit: keyed by session uid and a data key; cleared on unregister"},
    "ui/dynamics/profile_ops.py": {"_profile_names_memo": "hit: keyed by the file's stat"},
    "ui/examples.py": {"_CATALOG": "rebuilt by every catalog load", "_ITEMS": "rebuilt with _CATALOG",
                       "_TO_READ": "filled by the draw that starts a read, emptied by it and by unregister"},
    "ui/perf.py": {
        "_stats": "per panel class",
        "_panel_originals": "per patched class; emptied by unpatch",
        "_uilist_originals": "per patched class; emptied by unpatch",
        "_overlay_originals": "per patched hook; emptied by unpatch",
    },
    "ui/profile_selection.py": {
        "_accepted": "popped when read; cleared with the owner",
        "_refused": "popped when read or replaced",
        "_quiet": "a depth counter around the add-on's own writes",
    },
    "ui/icons/__init__.py": {
        "_previews": "static PNGs of the add-on; made at register, removed at unregister, no file describes them",
        "_gpu_images": "GPU copies of the same PNGs; dropped at unregister, no file describes them",
    },
    "ui/state.py": {
        "_carried": "cleared on every load",
        "_snap_items_cache": "hit: keyed by the scene, the translated templates and every object's name, uuid and type; rebuilt by any change",
    },
    "ui/state_types.py": {"NOT_ANIMATABLE": "filled once at import"},
}


def _module_mutables(tree):
    names = []
    for node in tree.body:
        targets = []
        value = None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        if value is None or not _is_mutable_literal(value):
            continue
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            # A table written out in capitals is a constant; state starts
            # empty or is named in lower case.
            if target.id.isupper() and not _is_empty(value):
                continue
            if target.id in ("classes", "_classes", "__all__"):
                continue  # the registration list, rebuilt by register()
            names.append(target.id)
    return names


def _is_empty(node) -> bool:
    if isinstance(node, (ast.List, ast.Set)):
        return not node.elts
    if isinstance(node, ast.Dict):
        return not node.keys
    return isinstance(node, ast.Call) and not node.args


def test_module_level_mutable_state_is_accounted_for():
    seen = {}
    for rel, tree in _sources():
        if rel.split("/")[0] not in {"core", "mcp", "ops", "models",
                                     "mesh_ops", "ui"}:
            continue
        for name in _module_mutables(tree):
            seen.setdefault(rel, set()).add(name)
    new = []
    for rel, names in sorted(seen.items()):
        known = MODULE_STATE.get(rel, {})
        for name in sorted(names - set(known)):
            new.append(f"{rel}:{name}")
    assert not new, (
        "module-level mutable state that lives as long as Blender does: say, in "
        "MODULE_STATE, which of file load, undo, scene switch, rename/delete and "
        "add-on reload can make it stale and what drops or re-checks it: "
        + ", ".join(new)
    )
    gone = [f"{rel}:{name}" for rel, known in MODULE_STATE.items()
            for name in known if name not in seen.get(rel, set())]
    assert not gone, f"MODULE_STATE names state that is gone: {gone}"
