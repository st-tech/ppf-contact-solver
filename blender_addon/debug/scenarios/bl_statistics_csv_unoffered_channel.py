# File: scenarios/bl_statistics_csv_unoffered_channel.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Export Statistics CSV run from a script without naming a value, for an
# object whose statistics do not include Location, is refused with a reason
# and writes no file.
#
# Background: the operator's value list holds only what the object's
# statistics support, and a call that names none reads the empty identifier.
# The operator opened the file, wrote the header, then failed on the lookup
# with a KeyError traceback, leaving a CSV holding only the header.
#
#   A. unnamed_value_refused_without_file: a contact-count-only object,
#      exported with no value named, is refused with an error naming the
#      values it offers (not a KeyError) and no file exists afterward.
#   B. named_value_still_exported: the same object with CONTACT_COUNT named
#      answers FINISHED and writes the file.
#
# Pure UI scenario: no server, no solver; the statistics manifest is
# installed directly.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    sc = imp(".core.statistics_cache")
    cbor2 = imp(".core.module").get_cbor2()
    api = imp(".ops.api")
    uuids = imp(".core.uuid_registry")

    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.active_object
    group = api.solver.create_group("csv", type="SHELL")
    group.add(obj.name)
    object_uuid = uuids.get_object_uuid(obj)
    contact_bit = sc.CHANNEL_BY_ID["CONTACT_COUNT"][3]
    sc.install_manifest(cbor2.dumps({
        "version": sc.STATISTICS_VERSION,
        "kind": sc.MANIFEST_KIND,
        "payload": {"objects": [{
            "object_index": 0,
            "object_uuid": object_uuid,
            "supported_channels": 1 << contact_bit,
        }]},
    }))
    out_dir = tempfile.mkdtemp()
    try:
        # B exports a value, which needs a frame under it.
        sc.write_frame_blob(cbor2.dumps({
            "version": sc.STATISTICS_VERSION, "kind": sc.FRAME_KIND,
            "payload": {"solver_frame": 0, "time_seconds": 0.0, "objects": [{
                "object_index": 0, "valid_channels": 1 << contact_bit,
                "location": [0.0, 0.0, 0.0], "volume": 0.0,
                "surface_area": 0.0, "area_stretch": 1.0, "rod_length": 0.0,
                "length_stretch": 1.0, "velocity": [0.0, 0.0, 0.0],
                "speed": 0.0, "acceleration": [0.0, 0.0, 0.0],
                "acceleration_magnitude": 0.0,
                "angular_velocity": [0.0, 0.0, 0.0], "angular_speed": 0.0,
                "angular_axis": [0.0, 0.0, 1.0], "volume_stretch": 1.0,
                "contact_count": 3}]}}), max_solver_frame=10)
        unnamed = os.path.join(out_dir, "unnamed.csv")
        try:
            status = sorted(bpy.ops.solver.export_statistics_csv(
                filepath=unnamed, object_uuid=object_uuid))
            raised = ""
        except Exception as exc:
            status, raised = [], type(exc).__name__ + ": " + str(exc)[-300:]
        result["checks"]["A_unnamed_value_refused_without_file"] = {
            "ok": not status and "Name the statistics value" in raised
            and "KeyError" not in raised and not os.path.exists(unnamed),
            "details": {"status": status, "raised": raised,
                        "file_left": os.path.exists(unnamed)},
        }

        named = os.path.join(out_dir, "named.csv")
        status = sorted(bpy.ops.solver.export_statistics_csv(
            filepath=named, object_uuid=object_uuid, channel="CONTACT_COUNT"))
        result["checks"]["B_named_value_still_exported"] = {
            "ok": status == ["FINISHED"] and os.path.isfile(named),
            "details": {"status": status, "file": os.path.isfile(named)},
        }
    finally:
        sc.clear_statistics_cache()
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
