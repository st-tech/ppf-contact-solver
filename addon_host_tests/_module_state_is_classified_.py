# File: _module_state_is_classified_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every module-level dict, list or set of the add-on says what ends it.
#
# Python state survives a file load, Revert, File > New and an undo, while the
# Blender data it describes does not. Passes 43 to 45 found caches keyed by an
# object's address or name that outlived the file they were read from (the
# Resolve Intersections report, the profile row's refusal, the hair boundary
# memo). A new module-level container therefore has to be listed here with its
# kind, and a container listed as CLEARED_ON_LOAD must show a clear in its own
# module:
#
#   CLEARED_ON_LOAD   describes the open file; dropped by a load handler, an
#                     undo handler or the code those call
#   CHECKED_ON_READ   describes the file too, but a read compares the identity
#                     (session uid, signature, stat) of what it was built from
#   PER_CONNECTION    describes the solver host; dropped when the connection ends
#   PER_SERVER        describes the MCP server process; dropped at Stop
#   PER_JOB           a running job's record, ended by the job
#   ADDON_LIFETIME    registration lists, constants and UI bookkeeping that no
#                     file describes

import ast
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "blender_addon")

STATE = {
    "core/example_catalog._parsed": "CHECKED_ON_READ",
    "core/material_presets._names": "ADDON_LIFETIME",
    "core/solved_frames._last": "CHECKED_ON_READ",
    "core/start_check.last_report": "ADDON_LIFETIME",
    "ui/dynamics/nozzle_view._draw_handle": "ADDON_LIFETIME",
    "__init__._deferred_timers": "ADDON_LIFETIME",
    "core/compat/__init__._migrated_scene_uids": "CLEARED_ON_LOAD",
    "core/compat/operators._classes": "ADDON_LIFETIME",
    "core/cache_files._open": "CLEARED_ON_LOAD",
    "core/cache_files._unread": "CLEARED_ON_LOAD",
    "core/cache_files._reading": "ADDON_LIFETIME",
    "core/cache_files._names": "CLEARED_ON_LOAD",
    "core/deferred._pending": "ADDON_LIFETIME",
    "core/op_reports._listening": "ADDON_LIFETIME",
    "core/gpu_devices._devices": "PER_CONNECTION",
    "core/hair_curves._boundary_memo": "CLEARED_ON_LOAD",
    "core/pattern._read": "CHECKED_ON_READ",
    "core/edit_sync._synced": "CLEARED_ON_LOAD",
    "core/edit_sync._done": "ADDON_LIFETIME",
    "core/edit_sync._edits": "ADDON_LIFETIME",
    "core/edit_sync._touches": "ADDON_LIFETIME",
    "core/edit_sync._drawing": "ADDON_LIFETIME",
    "core/edit_sync._own": "ADDON_LIFETIME",
    "core/girth._ways": "CHECKED_ON_READ",
    "mesh_ops/fasten_ops._read": "ADDON_LIFETIME",
    "mesh_ops/finished_ops._built": "CHECKED_ON_READ",
    "mesh_ops/finished_ops._made": "CHECKED_ON_READ",
    "mesh_ops/finished_ops._settable": "ADDON_LIFETIME",
    "mesh_ops/wear_ops._last_measured": "CHECKED_ON_READ",
    "core/remote_builds._builds": "PER_CONNECTION",
    "core/uuid_registry._read_watermark": "CLEARED_ON_LOAD",
    "core/uuid_registry._cache": "CLEARED_ON_LOAD",
    "core/uuid_registry._prev_names": "CLEARED_ON_LOAD",
    "core/uuid_registry._duplicate_detected": "CLEARED_ON_LOAD",
    "core/uuid_registry._settled_key": "CLEARED_ON_LOAD",
    "core/uuid_registry._edited_members": "CLEARED_ON_LOAD",
    "core/uuid_registry._hash_pass": "CLEARED_ON_LOAD",
    "core/client._heal_logged": "CLEARED_ON_LOAD",
    "core/pc2._capture_records": "CLEARED_ON_LOAD",
    "core/pc2._real_frames": "CLEARED_ON_LOAD",
    "core/pc2._dropped_files": "CLEARED_ON_LOAD",
    "core/pc2._moved_files": "CLEARED_ON_LOAD",
    "core/pc2._dropped_curve_poses": "CLEARED_ON_LOAD",
    "core/pc2._curve_cache": "CLEARED_ON_LOAD",
    "core/pc2._curve_cache_stat": "CLEARED_ON_LOAD",
    "core/pc2._handles_freed": "CLEARED_ON_LOAD",
    "core/pc2._saved_handle_types": "CLEARED_ON_LOAD",
    "core/pc2._curve_handler_error_reported": "CLEARED_ON_LOAD",
    "core/pc2._stale_static": "CLEARED_ON_LOAD",
    "core/pc2._static_deform_cache": "CLEARED_ON_LOAD",
    "core/pc2._pin_anim_cache": "CLEARED_ON_LOAD",
    "core/pc2._capture_carry": "CLEARED_ON_LOAD",
    "mcp/tool_steps._handed": "PER_JOB",
    "core/pc2._render_job": "PER_JOB",
    "core/facade._last_tick_status": "ADDON_LIFETIME",
    "core/facade._last_watch": "ADDON_LIFETIME",
    "core/encode_progress._state": "PER_JOB",
    "core/timer_failures._failures": "CLEARED_ON_LOAD",
    "core/stitch_cache._entries": "CHECKED_ON_READ",
    "core/fluid_cache._read": "CLEARED_ON_LOAD",
    "ui/dynamics/fluid_grid_preview._changed": "CLEARED_ON_LOAD",
    "ui/dynamics/fluid_grid_preview._meshes": "CLEARED_ON_LOAD",
    "ui/dynamics/fluid_grid_preview._answer": "CLEARED_ON_LOAD",
    "core/fluid_cache._listing": "CHECKED_ON_READ",
    "core/fluid_cache._placed": "CHECKED_ON_READ",
    "core/fluid_cache._extents": "CHECKED_ON_READ",
    "core/fluid_cache._signatures": "CHECKED_ON_READ",
    "core/force_field.NOT_YET": "CHECKED_ON_READ",
    "core/force_field._RECORDS": "CLEARED_ON_LOAD",
    "core/force_field._ENCODED": "CLEARED_ON_LOAD",
    "core/force_field._REPORT": "CLEARED_ON_LOAD",
    "core/force_field._PARTS": "CLEARED_ON_LOAD",
    "core/fluid_sim._PARTS": "CLEARED_ON_LOAD",
    "core/force_field._check_state": "PER_JOB",
    "core/encoder/__init__.__all__": "ADDON_LIFETIME",
    "mcp/sessions._sessions": "PER_SERVER",
    "mcp/subscriptions._subscriptions": "PER_SERVER",
    "mcp/decorators._handler_registry": "PER_SERVER",
    "mcp/task_system._mcp_task_queue": "PER_SERVER",
    "mcp/task_system._mcp_results": "PER_SERVER",
    "mcp/task_system._mcp_running": "PER_SERVER",
    "mcp/task_system._cancelled_tasks": "PER_SERVER",
    "mcp/task_system._orphaned_tasks": "PER_SERVER",
    "mcp/task_system._stoppers": "PER_SERVER",
    "mcp/blender_handlers._PENDING_CURVE_BUILDERS": "CLEARED_ON_LOAD",
    "mesh_ops/cleaning_ops._scan_cache": "CHECKED_ON_READ",
    "mesh_ops/stitch_line_ops.drawing": "CLEARED_ON_LOAD",
    "mesh_ops/hold_ops._found": "CHECKED_ON_READ",
    "core/sew_first._found": "CHECKED_ON_READ",
    "models/console._windows_probes": "PER_CONNECTION",
    "nodes/collider_view._batches": "CLEARED_ON_LOAD",
    "nodes/collider_view._handlers": "CLEARED_ON_LOAD",
    "nodes/collider_view.shown": "CLEARED_ON_LOAD",
    "nodes/editor._menus": "ADDON_LIFETIME",
    "nodes/editor._menus_of_actions": "ADDON_LIFETIME",
    "nodes/editor._waits_for": "CLEARED_ON_LOAD",
    "nodes/tree._CHOICE_ITEMS": "ADDON_LIFETIME",
    "nodes/tree.listed": "CLEARED_ON_LOAD",
    "nodes/map_view._batches": "CLEARED_ON_LOAD",
    "nodes/pickers._held": "CLEARED_ON_LOAD",
    "nodes/map_view._handlers": "CLEARED_ON_LOAD",
    "nodes/map_view.shown": "CLEARED_ON_LOAD",
    "nodes/tree._classes": "ADDON_LIFETIME",
    "nodes/tree.applied_in": "CLEARED_ON_LOAD",
    "nodes/tree.cautions": "CLEARED_ON_LOAD",
    "nodes/tree.checked": "CLEARED_ON_LOAD",
    "nodes/tree.reports": "CLEARED_ON_LOAD",
    "nodes/tree.states": "CLEARED_ON_LOAD",
    "ops/state_ops._classes": "ADDON_LIFETIME",
    "ops/zozo_contact_solver._generated_classes": "ADDON_LIFETIME",
    "ops/api/__init__.__all__": "ADDON_LIFETIME",
    "ui/addon_ops.classes": "ADDON_LIFETIME",
    "ui/capture.__all__": "ADDON_LIFETIME",
    "ui/perf._stats": "ADDON_LIFETIME",
    "ui/perf._panel_originals": "ADDON_LIFETIME",
    "ui/perf._uilist_originals": "ADDON_LIFETIME",
    "ui/perf._overlay_originals": "ADDON_LIFETIME",
    "ui/solver_control_ops.classes": "ADDON_LIFETIME",
    "ui/mcp_ops.classes": "ADDON_LIFETIME",
    "ui/connection_ops.classes": "ADDON_LIFETIME",
    "ui/install_ops.classes": "ADDON_LIFETIME",
    "ui/debug_ops.debug_results": "PER_JOB",
    "ui/debug_ops._render_anim_state": "PER_JOB",
    "ui/debug_ops._render_anim_last": "PER_JOB",
    "ui/debug_ops.classes": "ADDON_LIFETIME",
    "ui/examples._CATALOG": "ADDON_LIFETIME",
    "ui/examples._ITEMS": "ADDON_LIFETIME",
    "ui/examples._TO_READ": "ADDON_LIFETIME",
    "ui/profile_selection._accepted": "CLEARED_ON_LOAD",
    "ui/profile_selection._refused": "CLEARED_ON_LOAD",
    "ui/profile_selection._quiet": "ADDON_LIFETIME",
    "ui/icons/__init__._previews": "ADDON_LIFETIME",
    "ui/icons/__init__._gpu_images": "ADDON_LIFETIME",
    "ui/state.classes": "ADDON_LIFETIME",
    "ui/state._carried": "CLEARED_ON_LOAD",
    "ui/state._snap_items_cache": "CHECKED_ON_READ",
    "ui/dynamics/__init__.__all__": "ADDON_LIFETIME",
    "ui/dynamics/job_outcomes.last_outcomes": "CLEARED_ON_LOAD",
    "ui/dynamics/profile_ops._profile_names_memo": "CHECKED_ON_READ",
    "ui/dynamics/profile_ops.classes": "ADDON_LIFETIME",
    "ui/dynamics/bake_ops._bake_job": "PER_JOB",
    "ui/dynamics/flow_picture._before": "CLEARED_ON_LOAD",
    "core/edit_record._digests": "CLEARED_ON_LOAD",
    "ui/dynamics/overlay._overlay_cache": "CHECKED_ON_READ",
    "ui/dynamics/overlay._point_batch_cache": "CHECKED_ON_READ",
    "ui/dynamics/overlay._history_epoch": "ADDON_LIFETIME",
    "ui/dynamics/overlay._object_update_epoch": "ADDON_LIFETIME",
    "ui/dynamics/overlay._batch": "PER_JOB",
    "ui/dynamics/pin_capture_ops._capture_job": "PER_JOB",
    "ui/dynamics/static_deform_ops._capture_job": "PER_JOB",
    "ui/dynamics/panels._stitch_cache": "CLEARED_ON_LOAD",
    "ui/dynamics/tailor_panel._seam_cache": "CHECKED_ON_READ",
    "ui/dynamics/tailor_panel._info_cache": "CHECKED_ON_READ",
    "ui/dynamics/tailor_panel._fold_cache": "CHECKED_ON_READ",
    "ui/dynamics/tailor_panel._tack_cache": "CHECKED_ON_READ",
    "ui/dynamics/tailor_panel._runs_cache": "CHECKED_ON_READ",
    "ui/dynamics/tailor_mode._live": "PER_JOB",
    "mesh_ops/arrange_ops.last": "PER_JOB",
    "mesh_ops/flatten_ops.last_flattened": "PER_JOB",
    "mesh_ops/seam_ops.last_brought": "PER_JOB",
    "mesh_ops/highlight._live": "PER_JOB",
    "ui/dynamics/overlay_geometry/__init__.__all__": "ADDON_LIFETIME",
    "ui/dynamics/overlay_geometry/force_field._preview_errors": "CHECKED_ON_READ",
    "ui/dynamics/overlay_geometry/force_field._script_memo": "CHECKED_ON_READ",
    "ui/dynamics/overlay_geometry/pins._geometry_epochs": "CLEARED_ON_LOAD",
    "ui/dynamics/overlay_geometry/pins._object_dots": "CLEARED_ON_LOAD",
    "ui/dynamics/overlay_geometry/pins._object_epochs": "CLEARED_ON_LOAD",
}

CATEGORIES = {"CLEARED_ON_LOAD", "CHECKED_ON_READ", "PER_CONNECTION", "PER_SERVER",
              "PER_JOB", "ADDON_LIFETIME"}

_BUILDERS = ("dict", "list", "set", "OrderedDict", "defaultdict", "WeakKeyDictionary",
             "WeakValueDictionary", "deque")


def _containers():
    found = {}
    for here, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in ("debug", "__pycache__")]
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(here, name)
            with open(path, encoding="utf-8") as f:
                source = f.read()
            for node in ast.parse(source).body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                        and isinstance(node.targets[0], ast.Name):
                    target, value = node.targets[0].id, node.value
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                        and node.value is not None:
                    target, value = node.target.id, node.value
                else:
                    continue
                literal = isinstance(value, (ast.Dict, ast.List, ast.Set, ast.DictComp,
                                             ast.ListComp, ast.SetComp))
                empty = literal and not (getattr(value, "keys", None) or getattr(value, "elts", None)) \
                    and isinstance(value, (ast.Dict, ast.List, ast.Set))
                built = isinstance(value, ast.Call) and getattr(
                    value.func, "id", getattr(value.func, "attr", "")) in _BUILDERS
                if (literal or built) and (not target.isupper() or empty):
                    rel = os.path.relpath(path, ROOT).replace(os.sep, "/")[:-3]
                    found[rel + "." + target] = (path, source)
    return found


def test_every_module_level_container_is_classified():
    found = _containers()
    new = sorted(set(found) - set(STATE))
    gone = sorted(set(STATE) - set(found))
    assert not new, (
        "module-level containers with no entry in STATE (say what ends each: a "
        "file load, an undo, the connection, the server, a job): %s" % new)
    assert not gone, "STATE lists containers that no longer exist: %s" % gone
    assert set(STATE.values()) <= CATEGORIES


def test_a_container_of_the_file_shows_where_it_is_cleared():
    found = _containers()
    missing = []
    for key, kind in sorted(STATE.items()):
        if kind != "CLEARED_ON_LOAD":
            continue
        name = key.rsplit(".", 1)[1]
        source = found[key][1]
        cleared = re.search(
            r"\b%s\s*\.\s*(clear|pop|discard|remove)\(|\b%s\[0\]\s*=|^\s+%s\s*(:[^=\n]+)?=[^=]" % (
                (re.escape(name),) * 3), source, re.M)
        if not cleared:
            missing.append(key)
    assert not missing, "classified CLEARED_ON_LOAD but never cleared in its module: %s" % missing
