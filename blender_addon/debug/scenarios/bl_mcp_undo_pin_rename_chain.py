# File: scenarios/bl_mcp_undo_pin_rename_chain.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Undo and redo through two pin renames keep the pin and its capture file under
# one name.
#
# Background: the add-on remembered only the previous name of a renamed pin's
# capture file. After hold -> top -> end, undoing both and redoing one looked
# for the file under the name the SECOND rename had left, found nothing, and
# the pin encoded as captured with no capture.
#
#   A. undo_undo_redo: after rename, rename, undo, undo, redo the capture is
#      under the pin's name (top) and the flag is on.
#   B. redo_redo: and again after the second redo (end).
#   C. a_read_only_folder_is_raised_as_oserror: when the file cannot be renamed
#      back (a read-only folder on POSIX, a file held open on Windows) the
#      handler says so (an OSError after the other pins are done) and
#      the next step finds the file where it was.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [3500]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    import os
    import stat
    import sys
    import numpy as np
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])
    window = bpy.context.window_manager.windows[0]

    def undo():
        with bpy.context.temp_override(window=window):
            bpy.ops.ed.undo()

    def redo():
        with bpy.context.temp_override(window=window):
            bpy.ops.ed.redo()

    def push(message):
        with bpy.context.temp_override(window=window):
            bpy.ops.ed.undo_push(message=message)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    mesh = bpy.data.meshes.new("Cloth")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    cloth = bpy.data.objects.new("Cloth", mesh)
    bpy.context.scene.collection.objects.link(cloth)
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    group = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": group, "object_names": ["Cloth"]})
    cloth = bpy.data.objects["Cloth"]
    cloth.vertex_groups.new(name="hold").add([0, 1], 1.0, "REPLACE")
    call("add_pin_vertex_group",
         {"group_uuid": group, "vertex_group_identifier": "Cloth::hold"})
    frames = np.zeros((2, 2, 3), dtype=np.float32)
    pc2.write_pin_anim_pc2(cloth, "hold", frames, pc2.written_capture_record(cloth))
    scene = bpy.context.scene
    rna = groups_mod.get_active_group_by_uuid(scene, group)
    rna.pin_vertex_groups[0].has_captured_anim = True
    uid = cloth.get("_solver_uuid")

    def where():
        return [vg for vg in ("hold", "top", "end") if os.path.exists(
            pc2.get_pc2_path("%s__%s%s" % (uid, vg, pc2.PIN_DEFORM_SUFFIX)))]

    def state():
        item = groups_mod.get_active_group_by_uuid(
            bpy.context.scene, group).pin_vertex_groups[0]
        return (item.name, bool(item.has_captured_anim), where())

    # C first: one rename, its undo with the folder closed.
    push("captured")
    call("rename_pin_vertex_group", {"group_uuid": group,
         "vertex_group_identifier": "Cloth::hold", "new_name": "top"})
    directory = os.path.dirname(pc2.get_pc2_path("x"))
    # The folder is closed to the rename the undo makes. A read-only folder
    # does that on POSIX; Windows ignores a folder's read-only bit, and there
    # a file another handle holds open cannot be renamed instead.
    blocker = None
    if sys.platform == "win32":
        blocker = open(pc2.get_pc2_path(
            "%s__top%s" % (uid, pc2.PIN_DEFORM_SUFFIX)), "rb")
    else:
        os.chmod(directory, stat.S_IRUSR | stat.S_IXUSR)
    raised = None
    undo()
    try:
        pc2.reconcile_caches_after_step()
    except OSError as exc:
        raised = "OSError"
    except Exception as exc:
        raised = repr(exc)
    finally:
        if blocker is not None:
            blocker.close()
        else:
            os.chmod(directory, stat.S_IRWXU)
    stuck = state()
    pc2.reconcile_caches_after_step()
    mended = state()
    mcp_check(result, "C_a_read_only_folder_is_raised_as_oserror",
              raised == "OSError" and stuck[2] == ["top"]
              and mended == ("[Cloth][hold]", True, ["hold"]),
              {"raised": raised, "stuck": stuck, "mended": mended})

    push("again")
    call("rename_pin_vertex_group", {"group_uuid": group,
         "vertex_group_identifier": "Cloth::hold", "new_name": "top"})
    call("rename_pin_vertex_group", {"group_uuid": group,
         "vertex_group_identifier": "Cloth::top", "new_name": "end"})
    done = state()
    undo()
    undo()
    back = state()
    redo()
    once = state()
    mcp_check(result, "A_undo_undo_redo",
              done == ("[Cloth][end]", True, ["end"])
              and back == ("[Cloth][hold]", True, ["hold"])
              and once == ("[Cloth][top]", True, ["top"]),
              {"done": done, "back": back, "once": once})
    redo()
    twice = state()
    mcp_check(result, "B_redo_redo", twice == ("[Cloth][end]", True, ["end"]),
              {"twice": twice})

    call("clear_solver")
    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
