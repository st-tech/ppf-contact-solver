# File: scenarios/bl_shared_mesh_own_shape.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Copies of one mesh that do not ship alike. The encoder ships a mesh once and
# points identical ones at it (``mesh_ref``), and it judged "identical" by the
# base mesh: vertices, triangles and UVs. What ships is more than that. The
# vertices are the starting-frame evaluation, so a copy with another shape-key
# value simulated in the first copy's shape, and the sewing edges ride along,
# so a copy with a seam of its own lost it (or gave it to the others).
#
#   A. shares_only_what_is_alike -- the plain copy shares the first one's
#      mesh, and the lifted and the sewn copy ship their own.
#   B. each_ships_its_shape -- the lifted copy's shipped vertices stand at its
#      shape-key value and only the sewn copy carries a sewing edge.
#   C. fetched_start_pose -- after a real run, the first frame the solver
#      returns for each object is the shape it stood in.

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

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    def quad(name, x, sewn=False):
        verts = [(0, 0, 0), (0.3, 0, 0), (0.3, 0.3, 0), (0, 0.3, 0),
                 (0.4, 0, 0), (0.7, 0, 0), (0.7, 0.3, 0), (0.4, 0.3, 0)]
        faces = [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [(1, 4)] if sewn else [], faces)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        obj.location = (x, 0.0, 1.0)
        obj.shape_key_add(name="Basis")
        key = obj.shape_key_add(name="Lift")
        for i in (2, 3):
            key.data[i].co.z = 0.1
        key.value = 0.0
        return obj

    objs = {"First": quad("First", 0.0), "Plain": quad("Plain", 1.0),
            "Lifted": quad("Lifted", 2.0), "Sewn": quad("Sewn", 3.0, sewn=True)}
    objs["Lifted"].data.shape_keys.key_blocks["Lift"].value = 1.0
    dh.save_blend(PROBE_DIR, "shared_mesh_own_shape.blend")
    root = dh.configure_state(project_name="shared_mesh_own_shape", frame_count=3)
    group = dh.api.solver.create_group("Cloth", "SHELL")
    for name in objs:
        group.add(name)

    encoder_mesh = __import__(pkg + ".core.encoder.mesh", fromlist=["encode_obj"])
    data = dh.decode_addon_blob(encoder_mesh.encode_obj(bpy.context))
    shipped = {o["name"]: o for g in data for o in g.get("object", [])}
    refs = {n: ("mesh_ref" in o) for n, o in shipped.items()}
    dh.record("A_shares_only_what_is_alike",
              refs == {"First": False, "Plain": True, "Lifted": False, "Sewn": False},
              {"mesh_ref": refs})

    def shipped_z(name):
        o = shipped[name]
        if "mesh_ref" in o:
            o = next(x for x in shipped.values() if x["uuid"] == o["mesh_ref"])
        return float(np.asarray(o["vert"])[:, 2].max()), o.get("stitch") is not None

    facts = {n: shipped_z(n) for n in objs}
    dh.record("B_each_ships_its_shape",
              abs(facts["Lifted"][0] - 0.1) < 1e-6
              and all(abs(facts[n][0]) < 1e-6 for n in ("First", "Plain", "Sewn"))
              and {n: f[1] for n, f in facts.items()}
              == {"First": False, "Plain": False, "Lifted": False, "Sewn": True},
              {"shipped (max z, has stitch)": facts})

    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "shared_mesh_own_shape:build")
    dh.run_and_wait()
    dh.fetch_and_drain()
    heights = {}
    for name, obj in objs.items():
        frames = dh.read_pc2(dh.find_pc2_for(obj))
        heights[name] = float(np.asarray(frames[0])[:, 2].max())
    dh.record("C_fetched_start_pose",
              abs(heights["Lifted"] - 0.1) < 1e-4
              and all(abs(heights[n]) < 1e-4 for n in ("First", "Plain", "Sewn")),
              {"first_frame_max_local_z": heights})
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
