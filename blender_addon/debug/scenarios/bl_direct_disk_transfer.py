# File: scenarios/bl_direct_disk_transfer.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Co-located direct-disk transfer coverage.
#
# When the addon and server share a machine (local / win_native), the
# addon writes data.pickle / param.pickle straight to the project root
# on disk and sends only a tiny upload notice instead
# of streaming the payloads through the localhost socket. This is the
# production default; the rig forces every OTHER scenario back onto the
# streamed TCP transport (PPF_FORCE_TCP_TRANSFER=1, seeded in
# orchestrator.run_one) so the wire handlers stay under test. This
# scenario opts back out via its own KNOBS and verifies the disk path:
#
#   * the production gate (backends._force_tcp) resolves to disk;
#   * data.pickle / param.pickle / upload_id.txt land on disk under the
#     addon's canonical remote_root, and the on-disk pickle bytes match
#     the encoded payload (so it is this run's write, not a leftover);
#   * the server stamped the addon-minted upload_id and the data hash
#     via that notice, and the addon's status mirrors both (proving
#     the notify round-trip ran, not the streamed path which mints a
#     server-side id);
#   * an upload refused or aborted leaves the pickles as they were and
#     nothing staged, in the project or in the staging folder beside the
#     projects; one refused for a project with no folder (a Delete removed
#     it) makes no folder: the staging is outside every project; one whose
#     notice the server has whole leaves its staged files to the server (an
#     answer timing out while it commits, or its refusal, which reaches the
#     artist as written);
#   * a full run + fetch round-trips frames back off disk through the
#     direct receive_data read and applies them to the mesh.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True
# Opt this scenario out of the rig-wide PPF_FORCE_TCP_TRANSFER=1 default
# so it exercises the co-located direct-disk transport. Every other
# scenario keeps the streamed wire handlers under test.
KNOBS = {"PPF_FORCE_TCP_TRANSFER": "0"}

# RUNS ON THE REAL BACKEND, established by RUNNING it rather than by reading
# it. A full rig sweep against a CPU build passed it, and that run is the
# evidence this line rests on.
BACKENDS = ("real",)


_DRIVER_BODY = r'''
import os
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT_NAME = "direct_disk_transfer"

try:
    dh = DriverHelpers(pkg, result)
    backends = __import__(pkg + ".core.backends", fromlist=["_force_tcp"])
    encoder_mesh = __import__(pkg + ".core.encoder.mesh",
                              fromlist=["compute_data_hash"])
    encoder_params = __import__(pkg + ".core.encoder.params",
                                fromlist=["compute_param_hash"])

    # The production gate must resolve to disk here. If the knob did not
    # reach the Blender process (or default-on regressed), this fails
    # loudly instead of silently testing the TCP path.
    force_tcp = backends._force_tcp()
    dh.record(
        "direct_disk_selected",
        force_tcp is False,
        {"PPF_FORCE_TCP_TRANSFER": os.environ.get("PPF_FORCE_TCP_TRANSFER"),
         "force_tcp": force_tcp},
    )

    dh.log("setup")
    plane = dh.reset_scene_to_pinned_plane(name="DirectDiskMesh")
    blend_path = os.path.join(os.path.dirname(PROBE_DIR), "direct_disk.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    dh.configure_state(project_name=PROJECT_NAME, frame_count=4)

    # Register the plane as a solvable shell with a moving pin so the
    # run produces real output frames to round-trip back off disk.
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    pin = cloth.create_pin(plane.name, "AllPin")
    pin.move_by(delta=(0.1, 0.0, 0.0), frame_start=1, frame_end=4,
                transition="LINEAR")

    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
                     project_name=PROJECT_NAME)

    data_bytes, param_bytes = dh.encode_payload()
    data_hash = encoder_mesh.compute_data_hash(bpy.context)
    param_hash = encoder_params.compute_param_hash(bpy.context)

    # build_pipeline uploads (direct disk + its notice) then builds.
    dh.com.build_pipeline(data=data_bytes, param=param_bytes,
                          data_hash=data_hash, param_hash=param_hash,
                          message="direct_disk:build")
    deadline = time.time() + 90.0
    while time.time() < deadline:
        dh.facade.engine.dispatch(dh.events.PollTick())
        dh.facade.tick()
        s = dh.facade.engine.state
        if (s.activity.name == "IDLE"
                and s.solver.name in ("READY", "RESUMABLE", "FAILED")):
            break
        time.sleep(0.2)
    s = dh.facade.engine.state
    if s.solver.name == "FAILED":
        raise RuntimeError(build_failure_message(dh.facade, dh.com))

    # The addon wrote the pickles straight to its canonical root.
    root = s.remote_root
    data_pickle = os.path.join(root, "data.pickle")
    param_pickle = os.path.join(root, "param.pickle")
    upload_id_txt = os.path.join(root, "upload_id.txt")
    data_hash_txt = os.path.join(root, "data_hash.txt")

    files_on_disk = (os.path.isfile(data_pickle)
                     and os.path.isfile(param_pickle)
                     and os.path.isfile(upload_id_txt))
    dh.record(
        "pickles_written_to_disk",
        files_on_disk,
        {"root": root,
         "data.pickle": os.path.isfile(data_pickle),
         "param.pickle": os.path.isfile(param_pickle),
         "upload_id.txt": os.path.isfile(upload_id_txt)},
    )

    # The on-disk pickle must equal the bytes the addon encoded this
    # run, proving the direct write happened (not a stale leftover).
    disk_match = False
    try:
        with open(data_pickle, "rb") as f:
            disk_match = (f.read() == data_bytes)
    except OSError:
        pass
    dh.record("disk_pickle_matches_payload", disk_match,
              {"payload_bytes": len(data_bytes)})

    # The upload notice carried the addon-minted id; the server stamped it
    # to disk and echoed it back, so on-disk == addon state.
    on_disk_id = ""
    try:
        with open(upload_id_txt) as f:
            on_disk_id = f.read().strip()
    except OSError:
        pass
    on_disk_hash = ""
    try:
        with open(data_hash_txt) as f:
            on_disk_hash = f.read().strip()
    except OSError:
        pass
    dh.record(
        "upload_id_round_trip",
        bool(on_disk_id) and on_disk_id == s.server_upload_id,
        {"on_disk": on_disk_id, "state": s.server_upload_id},
    )
    dh.record(
        "data_hash_round_trip",
        bool(data_hash)
        and on_disk_hash == data_hash
        and s.server_data_hash == data_hash,
        {"on_disk": on_disk_hash, "state": s.server_data_hash,
         "computed": data_hash},
    )

    # An upload that is refused, or aborted between the two files, leaves the
    # project's pickles as they were and nothing staged behind.
    class _Refused:
        def __init__(self, *_a, **_k):
            raise RuntimeError("refused")

    for label, interrupt in (("refused", None),
                             ("aborted", iter((False, True)).__next__)):
        try:
            backends._upload_atomic_via_disk(
                _Refused, root, b"OTHER-DATA", b"OTHER-PARAM", PROJECT_NAME,
                None, interrupt, "x", "y")
            failed = ""
        except Exception as exc:
            failed = str(exc)
        with open(data_pickle, "rb") as f:
            kept = f.read() == data_bytes
        staging = os.path.join(os.path.dirname(root), backends.UPLOAD_STAGING_DIR)
        left = [n for d in (root, staging) if os.path.isdir(d)
                for n in os.listdir(d) if ".staged." in n]
        dh.record(f"{label}_upload_changes_nothing",
                  bool(failed) and kept and not left,
                  {"error": failed, "kept": kept, "left": left})

    # A notice the server has whole leaves the staged files to the server:
    # its answer timing out while it still commits must not have them removed
    # under the commit, and its refusal reaches the artist as it was written.
    class _Taken:
        def __init__(self, reply):
            self.reply = reply

        def settimeout(self, _t):
            pass

        def sendall(self, _b):
            pass

        def send(self, b):
            return len(b)

        def recv(self, _n):
            if self.reply is None:
                raise TimeoutError("timed out")
            out, self.reply = self.reply, b""
            return out

        def close(self):
            pass

    staging = os.path.join(os.path.dirname(root), backends.UPLOAD_STAGING_DIR)

    def staged_now():
        return sorted(os.path.join(d, n) for d in (root, staging) if os.path.isdir(d)
                      for n in os.listdir(d) if ".staged." in n)

    for label, reply in (("unanswered", None),
                         ("refused_by_server", b'{"error": "busy with project rig-other"}\n')):
        try:
            backends._upload_atomic_via_disk(
                lambda reply=reply: _Taken(reply), root, b"OTHER-DATA", b"OTHER-PARAM",
                PROJECT_NAME, None, None, "x", "y")
            failed = ""
        except Exception as exc:
            failed = str(exc)
        left = staged_now()
        with open(data_pickle, "rb") as f:
            kept = f.read() == data_bytes
        dh.record(f"{label}_notice_leaves_staged_to_server",
                  bool(failed) and kept and len(left) == 2
                  and (reply is None or failed == "busy with project rig-other"),
                  {"error": failed, "kept": kept, "left": left})
        # No server took this notice: the rig removes what it would have.
        for path in left:
            os.remove(path)

    absent = os.path.join(os.path.dirname(root), "rig-deleted-project")
    try:
        backends._upload_atomic_via_disk(
            _Refused, absent, b"D", b"P", "rig-deleted-project", None, None, "x", "y")
        failed = ""
    except Exception as exc:
        failed = str(exc)
    dh.record("refused_upload_makes_no_project_folder",
              bool(failed) and not os.path.exists(absent),
              {"error": failed, "folder_made": os.path.exists(absent)})

    # End-to-end: run + fetch reads the output frames back off disk via
    # the direct receive_data path and applies them to the mesh.
    dh.run_and_wait(timeout=90.0)
    dh.force_frame_query(expected_frames=1, timeout=30.0)
    dh.settle_idle(timeout=15.0)
    applied, total = dh.fetch_and_drain()
    pc2_path = dh.find_pc2_for(plane)
    dh.record(
        "round_trip_frames_applied",
        applied > 0 and total > 0 and applied >= total,
        {"applied": applied, "total": total, "pc2": pc2_path},
    )

except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
'''


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
