# File: scenarios/bl_mcp_statistics_start_frame.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A scene whose add-on state frame start differs from scene.frame_start, read
# through every statistics tool and the CSV. The first solver frame is the
# state's Start Frame (or the scene's start when use_scene_frame_start is on),
# and the listing, the record, the series, the CSV and the panel's own frame
# lookup must all place it on that same Blender frame.
#
#   A. explicit_start_frame: with use_scene_frame_start off, state.frame_start 20
#      and scene.frame_start 5, every tool puts solver frame 0 on frame 20; the
#      scene's frame 5 reads nothing.
#   B. scene_start_frame: with use_scene_frame_start on, the same tools put it
#      on the scene's frame 5, and frame 20 reads nothing.
#   C. csv_frames: the CSV's frame column is solver frame + the start the
#      listing reports, in both modes.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")

_CHECKS = (
    "A_explicit_start_frame",
    "B_scene_start_frame",
    "C_csv_frames",
)

_DRIVER_BODY = r"""
import os
import shutil
import tempfile

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

# The channels the synthesized run measures, and the mask bits they occupy in
# the cache's channel catalog. A solid measures a volume and a rod a length,
# so a real manifest carries a subset like this one rather than every channel.
SUPPORTED_IDS = ["LOCATION_X", "LOCATION_Y", "LOCATION_Z", "SPEED", "CONTACT_COUNT"]
SUPPORTED_MASK = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 11) | (1 << 24)
SPEED_BIT = 1 << 11
RECORDED_NAME = "StatsProbeAtRunTime"
DYNAMICS_TYPE = "SHELL"
MISSING_NAME = "NoSuchStatisticsObject"
LAST_SOLVER_FRAME = 3

# Solver frame, valid mask, location, speed, contact count, seconds. Solver
# frame 2 is deliberately absent, so the write of frame 3 leaves its record
# bytes present and zero, which is the state a zero-filled answer would hide.
# Every float here is exact in float32, which is the width the record packs
# them at, so the values compare exactly after the round trip.
FRAMES = (
    (0, SUPPORTED_MASK, (0.5, -1.25, 2.0), 3.5, 7, 0.0),
    (1, SUPPORTED_MASK, (0.75, -1.0, 2.5), 4.25, 9, 0.125),
    (3, SUPPORTED_MASK & ~SPEED_BIT, (1.5, 0.25, 3.0), 9.0, 12, 0.375),
)

stats = None
original_get_pc2_dir = None
cache_dir = ""

try:
    stats = __import__(pkg + ".core.statistics_cache", fromlist=["load_manifest"])
    cbor2 = __import__(pkg + ".core.module", fromlist=["get_cbor2"]).get_cbor2()
    encoder = __import__(pkg + ".core.encoder", fromlist=["resolve_start_frame"])
    models_groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    registry = __import__(
        pkg + ".core.uuid_registry", fromlist=["get_or_create_object_uuid"]
    )

    cache_dir = tempfile.mkdtemp(prefix="ppf_stats_scenario_")
    original_get_pc2_dir = stats.get_pc2_dir
    stats.get_pc2_dir = lambda: cache_dir
    result["phases"].append((time.time(), "cache_dir=%s" % cache_dir))

    # A plain mesh is enough: the tools key on the object's UUID, and nothing
    # here reaches the solver pipeline.
    scene = bpy.context.scene
    mesh = bpy.data.meshes.new("StatsProbeMesh")
    mesh.from_pydata([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], [], [(0, 1, 2)])
    mesh.update()
    probe = bpy.data.objects.new("StatsProbe", mesh)
    scene.collection.objects.link(probe)
    object_uuid = registry.get_or_create_object_uuid(probe)
    if not object_uuid:
        raise RuntimeError("the probe object was not assigned a UUID")
    if bpy.data.objects.get(MISSING_NAME) is not None:
        raise RuntimeError("%s is in the scene, so it cannot test a miss" % MISSING_NAME)
    expected_start = encoder.resolve_start_frame(models_groups.get_addon_data(scene).state)

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    result["phases"].append((time.time(), "mcp_started port=%d" % actual_port))

    def call(name, arguments, request_id):
        # A handler that runs and fails answers with a well-formed result
        # carrying isError, so a refusal is read off the payload rather than
        # off a JSON-RPC error frame.
        payload, raw = mcp_tool(pkg, url, name, arguments, request_id=request_id)
        return payload, bool(raw.get("isError")), payload.get("message") or ""

    # ----- synthesize the cache the frame-fetch path would write --
    def manifest_blob():
        return cbor2.dumps({
            "version": stats.STATISTICS_VERSION,
            "kind": stats.MANIFEST_KIND,
            "payload": {
                "objects": [
                    {
                        "object_index": 0,
                        "object_uuid": object_uuid,
                        "object_name": RECORDED_NAME,
                        "dynamics_type": DYNAMICS_TYPE,
                        "supported_channels": SUPPORTED_MASK,
                    }
                ]
            },
        })

    def frame_blob(solver_frame, valid, location, speed, contact_count, seconds):
        entry = {
            "object_index": 0,
            "valid_channels": valid,
            "location": list(location),
            "velocity": [0.0, 0.0, 0.0],
            "acceleration": [0.0, 0.0, 0.0],
            "angular_velocity": [0.0, 0.0, 0.0],
            "angular_axis": [0.0, 0.0, 0.0],
            "speed": speed,
            "contact_count": contact_count,
        }
        # The solver writes every field of a record; the channels outside the
        # valid mask carry zero.
        for name in ("volume", "surface_area", "area_stretch", "rod_length",
                     "length_stretch", "acceleration_magnitude", "angular_speed",
                     "volume_stretch"):
            entry[name] = 0.0
        return cbor2.dumps({
            "version": stats.STATISTICS_VERSION,
            "kind": stats.FRAME_KIND,
            "payload": {
                "solver_frame": solver_frame,
                "time_seconds": seconds,
                "objects": [entry],
            },
        })

    manifest = stats.install_manifest(manifest_blob())
    for frame_spec in FRAMES:
        stats.write_frame_blob(
            frame_blob(*frame_spec), manifest, max_solver_frame=LAST_SOLVER_FRAME
        )
    result["phases"].append((time.time(), "cache_written"))

    state = models_groups.get_addon_data(scene).state
    scene.frame_start = 5
    state.frame_start = 20
    csv_dir = tempfile.mkdtemp(prefix="ppf_stats_csv_")

    def read_all(request_base):
        listing, _e, _m = call("list_statistics_objects", {}, request_base)
        series, _e, _m = call(
            "get_object_statistics_series",
            {"object_name": probe.name, "channel": "SPEED"}, request_base + 1)
        hits = {}
        for frame in (5, 6, 20, 21):
            record, is_error, _m = call(
                "get_object_statistics",
                {"object_name": probe.name, "frame": frame}, request_base + 2 + frame)
            hits[frame] = None if is_error else record.get("solver_frame")
        path = os.path.join(csv_dir, "speed_%d.csv" % request_base)
        call("export_statistics_csv",
             {"object_name": probe.name, "value": "SPEED", "filepath": path},
             request_base + 40)
        with open(path) as handle:
            rows = [line.strip().split(",") for line in handle][1:]
        return listing, series, hits, [int(row[0]) for row in rows]

    for label, scene_start, expected in (("A_explicit_start_frame", False, 20),
                                         ("B_scene_start_frame", True, 5)):
        state.use_scene_frame_start = scene_start
        listing, series, hits, csv_frames = read_all(100 if expected == 20 else 200)
        other = 5 if expected == 20 else 20
        mcp_check(
            result, label,
            listing.get("start_frame") == expected
            and series.get("start_frame") == expected
            and [s["frame"] for s in series["samples"]]
            == [expected, expected + 1, expected + 3]
            and hits[expected] == 0 and hits[expected + 1] == 1
            and hits[other] is None,
            {"listing": listing.get("start_frame"), "series": series,
             "hits": hits})
        result.setdefault("csv", {})[label] = csv_frames

    mcp_check(
        result, "C_csv_frames",
        result["csv"]["A_explicit_start_frame"] == [20, 21, 23]
        and result["csv"]["B_scene_start_frame"] == [5, 6, 8],
        result["csv"])
    mcp_mod.stop_mcp_server()
except Exception as exc:
    import traceback
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
finally:
    if original_get_pc2_dir is not None:
        stats.get_pc2_dir = original_get_pc2_dir
    if cache_dir:
        shutil.rmtree(cache_dir, ignore_errors=True)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in _CHECKS:
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
