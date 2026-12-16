# File: scenarios/bl_transfer_missing_uuid.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Transfer on a scene whose group record carries no UUID, as a record a script
# added does. The check that names such objects ran after the lookup that
# raises on them, so the press ended in a traceback.
#
#   A. record_without_uuid_is_refused_by_name: Transfer is refused with
#      "Objects missing UUID: Sheet. Run UUID Migration first." and nothing
#      else.
#   B. migrated_record_transfers: after Run UUID Migration the same Transfer
#      is accepted and builds.
#   C. gone_record_is_named: a record with no UUID and no object of its name
#      is refused with the message that says to remove it, not to migrate.
#   D. gone_record_removes: Remove Object takes that record and its pin, and
#      leaves the other member's pin, though it has no UUID either.
#   E. group_with_such_record_deletes: Delete Group takes the group whole.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True

# headless-ok: no window, no GL, no popups; the stages run inside the call.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "transfer_missing_uuid"


try:
    dh = DriverHelpers(pkg, result)

    def wait(predicate, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if predicate():
                return True
            time.sleep(0.05)
        return False

    def press_transfer():
        try:
            bpy.ops.solver.transfer("EXEC_DEFAULT", at_once=True)
            return ""
        except RuntimeError as exc:
            return str(exc).strip()

    plane = dh.reset_scene_to_pinned_plane(name="Sheet")
    root = dh.configure_state(project_name=PROJECT, frame_count=4)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
    wait(lambda: dh.facade.engine.state.server.name != "UNKNOWN", 30.0)
    wait(lambda: not dh.com.busy(), 30.0)

    groups = __import__(pkg + ".models.groups", fromlist=["iterate_active_object_groups"])
    group = next(iter(groups.iterate_active_object_groups(bpy.context.scene)))
    group.assigned_objects[0].uuid = ""

    raised = press_transfer()
    dh.record("A_record_without_uuid_is_refused_by_name",
              raised == "Error: Objects missing UUID: Sheet. Run UUID Migration first.",
              {"raised": raised[-600:]})

    bpy.ops.debug.run_uuid_migration()
    raised = press_transfer()
    built = not raised and wait(
        lambda: not dh.com.busy()
        and dh.facade.engine.state.solver.name == "READY", 60.0)
    dh.record("B_migrated_record_transfers", built,
              {"raised": raised[-600:], "error": dh.com.error})

    group = next(iter(groups.iterate_active_object_groups(bpy.context.scene)))
    ghost = group.assigned_objects.add()
    ghost.name = "Ghost"
    pin = group.pin_vertex_groups.add()
    pin.name = "[Ghost][Top]"
    group.pin_vertex_groups[0].object_uuid = ""
    raised = press_transfer()
    dh.record("C_gone_record_is_named",
              raised == "Error: Group members with no UUID and no object in this "
              "file: Ghost. Remove them from their groups.",
              {"raised": raised[-600:]})

    group.assigned_objects_index = len(group.assigned_objects) - 1
    bpy.ops.object.remove_object_from_group(group_index=0)
    members = [a.name for a in group.assigned_objects]
    pins = [p.name for p in group.pin_vertex_groups]
    dh.record("D_gone_record_removes",
              members == ["Sheet"] and pins == ["[Sheet][AllPin]"],
              {"members": members, "pins": pins})

    ghost = group.assigned_objects.add()
    ghost.name = "Ghost"
    bpy.ops.object.delete_group(group_index=0)
    left = [g.name for g in groups.iterate_active_object_groups(bpy.context.scene)]
    dh.record("E_group_with_such_record_deletes", left == [], {"left": left})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
