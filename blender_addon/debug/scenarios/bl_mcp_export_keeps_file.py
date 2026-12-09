# File: scenarios/bl_mcp_export_keeps_file.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An export or a profile save that fails leaves the file at its path as it was.
#
# Background: the USD and Alembic exporters and the profile writer were given
# the destination itself. Blender's USD exporter deletes an existing file it
# cannot write, and on a full disk answers FINISHED over a truncated one, so
# the tool reported a cache it had not written; a profile save cut short
# destroyed every entry of the file.
#
# No server, no solver. The full disk is a file size limit, which Windows has
# not got; that half runs on POSIX alone. Alembic is left out of it: Blender
# aborts the process on a failed Alembic write.
#
#   A. replaces_on_success: each writer replaces the file with a whole one,
#      the textures a USD file refers to beside it, and no working folder.
#   B. read_only_file_kept: each refuses a read-only destination, untouched.
#   C. folder_at_path_kept: an export refuses a folder at its path.
#   D. full_disk_keeps_the_file: an error, and the old bytes.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os, shutil, stat, sys, tempfile
import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

folder = tempfile.mkdtemp(prefix="ppf_export_keep_")
mcp_mod = None
try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    pc2 = imp(".core.pc2")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "export.blend"))
    out = os.path.join(folder, "out")
    os.makedirs(out)

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=100, y_subdivisions=100)
    obj = bpy.context.object
    base = np.array([v.co[:] for v in obj.data.vertices], dtype=np.float32)
    path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pc2.write_pc2(path, [base, base + 1.0])
    pc2.setup_mesh_cache_modifier(obj, path, frame_start=1.0)

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    def call(tool_name, **arguments):
        payload, raw = mcp_tool(pkg, url, tool_name, arguments, timeout=60.0)
        return payload, bool(raw.get("isError"))

    PROFILE = b"[kept]\nfriction = 0.25\n" + b"# padding\n" * 8
    OLD = b"the file that was there"

    def writer(kind, destination):
        if kind == "profile":
            return call("save_profile", kind="SCENE", name="added", path=destination)
        tool = "export_alembic" if kind == "abc" else "export_usd"
        return call(tool, filepath=destination)

    def put(destination, data):
        with open(destination, "wb") as handle:
            handle.write(data)

    def get(destination):
        if not os.path.isfile(destination):
            return None
        with open(destination, "rb") as handle:
            return handle.read()

    def whole(kind, destination):
        data = get(destination) or b""
        if kind == "profile":
            return b"[kept]" in data and b"[added]" in data
        if kind == "abc":
            return data[:5] == b"Ogawa"
        from pxr import Usd, UsdUtils
        stage = Usd.Stage.Open(destination)
        # The world light's texture the exporter writes beside the file.
        _, _, unresolved = UsdUtils.ComputeAllDependencies(destination)
        return bool(list(stage.Traverse())) and not unresolved

    KINDS = {"usdc": "c.usdc", "usda": "a.usda", "usdz": "z.usdz",
             "abc": "m.abc", "profile": "p.toml"}

    def before_bytes(kind):
        return PROFILE if kind == "profile" else OLD

    rows = {}
    for kind, name in KINDS.items():
        destination = os.path.join(out, name)
        put(destination, before_bytes(kind))
        payload, failed = writer(kind, destination)
        rows[kind] = {"failed": failed, "reply": payload,
                      "whole": not failed and whole(kind, destination)}
    leftovers = sorted(set(os.listdir(out)) - set(KINDS.values()) - {"textures"})
    mcp_check(result, "A_replaces_on_success",
              all(row["whole"] for row in rows.values()) and not leftovers,
              {"rows": rows, "leftovers": leftovers})

    rows = {}
    for kind, name in KINDS.items():
        destination = os.path.join(out, "ro_" + name)
        put(destination, before_bytes(kind))
        os.chmod(destination, stat.S_IREAD)
        payload, failed = writer(kind, destination)
        rows[kind] = {"failed": failed, "reply": payload,
                      "kept": get(destination) == before_bytes(kind)}
        if os.path.exists(destination):
            os.chmod(destination, stat.S_IREAD | stat.S_IWRITE)
    mcp_check(result, "B_read_only_file_kept",
              all(row["failed"] and row["kept"] for row in rows.values()), rows)

    rows = {}
    for kind in ("usdc", "usda", "usdz", "abc"):
        destination = os.path.join(out, "folder_" + KINDS[kind])
        os.makedirs(destination)
        payload, failed = writer(kind, destination)
        rows[kind] = {"failed": failed, "reply": payload,
                      "kept": os.path.isdir(destination)}
    mcp_check(result, "C_folder_at_path_kept",
              all(row["failed"] and row["kept"] for row in rows.values()), rows)

    if sys.platform != "win32":
        import resource, signal
        kinds = ("usdc", "usda", "profile")
        full = {k: os.path.join(out, "full_" + KINDS[k]) for k in kinds}
        for kind, destination in full.items():
            put(destination, before_bytes(kind))
        # A write past the limit then fails with an error, as on a full disk.
        handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        limits = resource.getrlimit(resource.RLIMIT_FSIZE)
        rows = {}
        try:
            for kind, destination in full.items():
                size = 64 if kind == "profile" else 20000
                resource.setrlimit(resource.RLIMIT_FSIZE, (size, limits[1]))
                try:
                    payload, failed = writer(kind, destination)
                finally:
                    resource.setrlimit(resource.RLIMIT_FSIZE, limits)
                data = get(destination)
                rows[kind] = {"failed": failed, "reply": payload,
                              "kept": data == before_bytes(kind),
                              "size": None if data is None else len(data)}
        finally:
            signal.signal(signal.SIGXFSZ, handler)
        leftovers = [n for n in os.listdir(out) if n.startswith(".ppf-writing-")]
        mcp_check(result, "D_full_disk_keeps_the_file",
                  all(row["failed"] and row["kept"] for row in rows.values())
                  and not leftovers, {"rows": rows, "leftovers": leftovers})
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
finally:
    if mcp_mod is not None:
        mcp_mod.stop_mcp_server()
    shutil.rmtree(folder, ignore_errors=True)
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
