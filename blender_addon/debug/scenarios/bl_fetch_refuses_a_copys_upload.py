# File: scenarios/bl_fetch_refuses_a_copys_upload.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A copy of a file, saved under another name with the same project name,
# transferred and ran. The server holds one upload per project name, so back in
# the first file Fetch All wrote the copy's run over this file's animation, and
# said nothing.
#
#   A. recorded     -- Transfer records the upload in the file.
#   B. refused      -- after the copy's upload, Fetch All is refused in the
#                      first file, its animation stays, and the panel counts
#                      none of the copy's frames as unfetched.
#   C. live_refused -- the copy's run arriving live is not applied either.
#   D. stale_record -- a record older than the upload (the file was not saved
#                      after its Transfer) over the scene that was sent fetches,
#                      and takes the upload as its own.
#   E. no_record    -- a file with no record (an earlier release) fetches.
#   F. new_params   -- Update Params moves the record with it.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
# A full build, run and fetch needs Blender's event loop.
PLATFORMS = ("linux", "darwin")

_DRIVER_BODY = r"""
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
NAME = "fetch_refuses_a_copys_upload"

try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3, size=0.5,
                                    location=(0.0, 0.0, 1.0))
    sheet = bpy.context.active_object
    sheet.name = "Sheet"
    dh.save_blend(PROBE_DIR, NAME + ".blend")
    root = dh.configure_state(project_name=NAME, frame_count=4)
    dh.api.solver.create_group("Cloth", "SHELL").add("Sheet")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=NAME)
    bake = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["x"])

    def state():
        return dh.groups.get_addon_data(bpy.context.scene).state

    def settle(seconds=60.0, built=True):
        quiet, deadline = 0, time.time() + seconds
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            dh.client.apply_animation()
            s = dh.facade.engine.state
            done = (s.activity.name == "IDLE"
                    and (not built or s.solver.name in ("READY", "RESUMABLE", "FAILED"))
                    and not dh.com.busy() and not dh.com.frames_arriving())
            quiet = quiet + 1 if done else 0
            if quiet >= 5:
                return
            time.sleep(0.1)
        raise RuntimeError("did not settle: %s %s %s %r" % (
            s.activity.name, s.solver.name, dh.com.info.status.value, dh.com.error))

    def press(op, **kw):
        try:
            answer = sorted(op(**kw))
        except RuntimeError as exc:
            return str(exc)
        settle()
        return answer

    def cache():
        modifier = sheet.modifiers.get("ContactSolverCache")
        if modifier is None:
            return b""
        with open(bpy.path.abspath(modifier.filepath), "rb") as f:
            return f.read()

    def fetch():
        return press(bpy.ops.solver.fetch_remote_data)

    def transfer_and_run():
        steps = [press(bpy.ops.solver.transfer, at_once=True)]
        if bpy.ops.solver.clear_animation.poll():
            bpy.ops.solver.clear_animation()
        steps.append(press(bpy.ops.solver.run, at_once=True))
        return steps

    def set_record(value):
        if hasattr(state(), "sent_upload_json"):
            state().sent_upload_json = value

    def server_hashes():
        s = dh.facade.engine.state
        return {"data": s.server_data_hash, "param": s.server_param_hash}

    def recorded():
        record = dict(getattr(state(), "sent_upload", dict)())
        record.pop("project", None)
        return record

    settle(built=False)
    result["phases"].append(str(transfer_and_run()))
    result["phases"].append(str(fetch()))
    own_record = getattr(state(), "sent_upload_json", "")
    own_gravity = tuple(state().gravity_3d)
    dh.record("A_recorded", bool(own_record) and recorded() == server_hashes(),
              {"record": recorded(), "server": server_hashes()})
    own_frames = cache()

    # The copy: other settings, its own Transfer and Run.
    state().gravity_3d = (6.0, 0.0, -9.8)
    transfer_and_run()
    # Back in the first file: its settings, its record, its animation.
    fetch()
    state().fetched_frame.clear()
    state().gravity_3d = own_gravity
    set_record(own_record)
    before = cache()
    pressed = fetch()
    facts = {"pressed": str(pressed), "kept": cache() == before,
             "had_frames": len(before), "unfetched": bake.unfetched_frame_count(bpy.context.scene)}
    dh.record("B_refused", "another upload" in str(pressed) and facts["kept"]
              and facts["unfetched"] == 0, facts)

    # The copy's run again, its frames arriving while this file is shown.
    bpy.ops.solver.clear_animation()
    own_shape = cache()
    dh.com.set_error("")
    dh.com.run(bpy.context)
    settle()
    facts = {"error": dh.com.error, "applied": len(cache()) - len(own_shape),
             "fetched": state().convert_fetched_frames_to_list()}
    dh.record("C_live_refused", "another upload" in facts["error"] and facts["applied"] == 0,
              facts)

    # The scene the server holds, under a record of an older upload.
    state().gravity_3d = (6.0, 0.0, -9.8)
    dh.com.set_error("")
    pressed = fetch()
    facts = {"pressed": str(pressed), "record": recorded(), "server": server_hashes()}
    dh.record("D_stale_record", "another upload" not in str(pressed)
              and facts["record"] == facts["server"]
              and state().convert_fetched_frames_to_list() != [], facts)

    set_record("")
    state().gravity_3d = own_gravity
    bpy.ops.solver.clear_animation()
    pressed = fetch()
    facts = {"pressed": str(pressed),
             "fetched": state().convert_fetched_frames_to_list()}
    dh.record("E_no_record", bool(facts["fetched"]), facts)

    state().gravity_3d = (6.0, 0.0, -9.8)
    bpy.ops.solver.clear_animation()
    transfer_and_run()
    state().gravity_3d = (0.0, 3.0, -9.8)
    pressed = press(bpy.ops.solver.update_params)
    facts = {"pressed": str(pressed), "record": recorded(), "server": server_hashes()}
    dh.record("F_new_params", facts["record"] == facts["server"], facts)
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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
