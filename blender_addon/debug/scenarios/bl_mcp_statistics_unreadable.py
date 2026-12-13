# File: scenarios/bl_mcp_statistics_unreadable.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The statistics tools, the panel and Export CSV agree on a cache they cannot
# read, and on one that holds no frame.
#
#   A. ``unreadable_manifest_is_named_not_raised`` -- with a manifest file
#      that does not decode, the panel's draw puts the reason on a line
#      (it used to raise out of draw()), and list_statistics_objects,
#      get_object_statistics and export_statistics_csv refuse with that
#      reason and write no file.
#   B. ``export_with_no_frame_is_refused`` -- a manifest with no frame
#      written: export_statistics_csv and the operator refuse and leave no
#      file (they used to answer "Exported" with a header-only file).
#   C. ``export_with_a_frame_still_writes`` -- once a frame is written the
#      same call writes a file of header and one row.
#   D. ``unreadable_cache_file_is_named`` -- a cache file that cannot be
#      opened (no read permission; skipped where the account ignores
#      permissions) is named by the series tool, not left as a bare OS error.
#
# Pure UI scenario: no server, no solver; the cache is written directly.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: the panel is drawn into a stub layout; no window or GL.
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import os, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}

try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    sc = imp(".core.statistics_cache")
    cbor2 = imp(".core.module").get_cbor2()
    api = imp(".ops.api")
    uuids = imp(".core.uuid_registry")
    stats_ui = imp(".ui.dynamics.statistics")
    reg = imp(".mcp.decorators").get_handler_registry()

    def tool(name, args):
        return reg[name]["func"](args)

    def refusal(name, args):
        reply = tool(name, args)
        return str(reply.get("message")) if reply.get("status") == "error" else None

    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.active_object
    group = api.solver.create_group("stats", type="SHELL")
    group.add(obj.name)
    object_uuid = uuids.get_object_uuid(obj)
    out_dir = tempfile.mkdtemp(prefix="stats_unreadable_")
    speed_bit = sc.CHANNEL_BY_ID["SPEED"][3]
    mask = 1 << speed_bit
    manifest_blob = cbor2.dumps({
        "version": sc.STATISTICS_VERSION, "kind": sc.MANIFEST_KIND,
        "payload": {"objects": [{
            "object_index": 0, "object_uuid": object_uuid,
            "object_name": obj.name, "dynamics_type": "SHELL",
            "supported_channels": mask}]},
    })

    class Stub:
        def __init__(self, sink):
            self.sink = sink
        def label(self, text="", **_kw):
            self.sink.append(text)
        def __getattr__(self, _name):
            return lambda *a, **k: Stub(self.sink)

    def draw_lines():
        lines = []
        panel = type("P", (), {"layout": Stub(lines)})()
        stats_ui.STATISTICS_PT_Statistics.draw(panel, bpy.context)
        return lines

    def frame_blob():
        values = {"object_index": 0, "valid_channels": mask,
                  "location": [0.0, 0.0, 0.0], "volume": 0.0,
                  "surface_area": 0.0, "area_stretch": 1.0,
                  "rod_length": 0.0, "length_stretch": 1.0,
                  "velocity": [0.0, 0.0, 0.0], "speed": 2.5,
                  "acceleration": [0.0, 0.0, 0.0],
                  "acceleration_magnitude": 0.0,
                  "angular_velocity": [0.0, 0.0, 0.0], "angular_speed": 0.0,
                  "angular_axis": [0.0, 0.0, 1.0], "volume_stretch": 1.0,
                  "contact_count": 0}
        return cbor2.dumps({
            "version": sc.STATISTICS_VERSION, "kind": sc.FRAME_KIND,
            "payload": {"solver_frame": 0, "time_seconds": 0.0,
                        "objects": [values]}})

    try:
        # --- A: a manifest that does not decode
        sc.install_manifest(manifest_blob)
        manifest_file = sc._manifest_path()
        with open(manifest_file, "wb") as handle:
            handle.write(b"\x00 not cbor")
        target = os.path.join(out_dir, "a.csv")
        try:
            lines = draw_lines()
            drawn = None
        except Exception as exc:
            lines, drawn = [], type(exc).__name__ + ": " + str(exc)
        listed = refusal("list_statistics_objects", {})
        read = refusal("get_object_statistics", {"object_name": obj.name, "frame": 1})
        exported = refusal("export_statistics_csv", {
            "object_name": obj.name, "value": "SPEED", "filepath": target})
        check("A_unreadable_manifest_is_named_not_raised",
              drawn is None and any("statistics" in line for line in lines)
              and all(text and "statistics" in text and "rerun" in text
                      for text in (listed, read, exported))
              and not os.path.exists(target),
              {"drawn_raised": drawn, "lines": lines, "listed": listed,
               "read": read, "exported": exported})

        # --- B: a manifest with no frame
        sc.clear_statistics_cache()
        sc.install_manifest(manifest_blob)
        target = os.path.join(out_dir, "b.csv")
        refused = refusal("export_statistics_csv", {
            "object_name": obj.name, "value": "SPEED", "filepath": target})
        try:
            op_status = sorted(bpy.ops.solver.export_statistics_csv(
                filepath=os.path.join(out_dir, "b2.csv"),
                object_uuid=object_uuid, channel="SPEED"))
            op_raised = ""
        except Exception as exc:
            op_status, op_raised = [], str(exc)
        check("B_export_with_no_frame_is_refused",
              refused is not None and "No statistics are recorded" in refused
              and not os.path.exists(target) and not op_status
              and "No statistics are recorded" in op_raised
              and not os.path.exists(os.path.join(out_dir, "b2.csv")),
              {"refused": refused, "op_status": op_status, "op_raised": op_raised})

        # --- C: with a frame
        sc.write_frame_blob(frame_blob(), max_solver_frame=10)
        imp(".core.cache_files").release_all()
        target = os.path.join(out_dir, "c.csv")
        done = tool("export_statistics_csv", {
            "object_name": obj.name, "value": "SPEED", "filepath": target})
        rows = open(target).read().split() if os.path.exists(target) else []
        check("C_export_with_a_frame_still_writes",
              done.get("status") == "success" and len(rows) == 2
              and rows[1].endswith(",2.5"),
              {"done": done, "rows": rows})

        # --- D: a cache file the account cannot read
        path = sc._object_path(object_uuid)
        os.chmod(path, 0)
        try:
            try:
                open(path, "rb").close()
                ignored = True
            except OSError:
                ignored = False
            if ignored:
                check("D_unreadable_cache_file_is_named", True,
                      {"skipped": "this account reads a file with no permission"})
            else:
                text = refusal("get_object_statistics_series", {
                    "object_name": obj.name, "channel": "SPEED"})
                check("D_unreadable_cache_file_is_named",
                      text is not None and "cannot be read" in text,
                      {"text": text})
        finally:
            os.chmod(path, 0o644)
    finally:
        imp(".core.cache_files").release_all()
        sc.clear_statistics_cache()
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
