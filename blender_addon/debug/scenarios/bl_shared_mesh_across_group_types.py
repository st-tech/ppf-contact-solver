# File: scenarios/bl_shared_mesh_across_group_types.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# One mesh content in four group types. The encoder ships a mesh once and
# points identical ones at it (``mesh_ref``), and the decoder builds a
# duplicate from the canonical object's asset: a tetrahedralized one for a
# SOLID, a surface for a SHELL or a PDRD body. Shared across group types, a
# PDRD cube that came after a SOLID cube of the same mesh was handed the tet
# asset and the build failed ("as_pdrd() requires a Tri (surface) asset"),
# and a SHELL one would have been simulated as a volume. A mesh is now shared
# only within one group type.
#
#   A. no_mesh_ref_across_types -- every mesh_ref the encoder writes points
#      at an object of the same group type, while two SOLID copies still
#      share one.
#   B. build_succeeds -- the build of a SOLID, a SHELL, a PDRD and a STATIC
#      cube of one mesh, plus a second SOLID copy, ends ready to run.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_cube_add(size=0.3, location=(0.0, 0.0, 0.5))
    first = bpy.context.active_object
    first.name = "SolidA"
    made = {"SolidA": first}
    for i, name in enumerate(("SolidB", "Body", "Shell", "Floor")):
        dup = first.copy()
        dup.data = first.data.copy()
        dup.name = name
        dup.location = (0.6 * (i + 1), 0.0, 0.5 if name != "Floor" else -1.0)
        bpy.context.collection.objects.link(dup)
        made[name] = dup
    dh.save_blend(PROBE_DIR, "shared_mesh_across_group_types.blend")
    root = dh.configure_state(project_name="shared_mesh_types", frame_count=3)
    types = {}
    for kind, names in (("SOLID", ["SolidA", "SolidB"]), ("PDRD", ["Body"]),
                        ("SHELL", ["Shell"]), ("STATIC", ["Floor"])):
        g = dh.api.solver.create_group(kind.title(), kind)
        for n in names:
            g.add(n)
            types[n] = kind

    encoder_mesh = __import__(pkg + ".core.encoder.mesh",
                              fromlist=["encode_obj", "compute_data_hash"])
    encoder_params = __import__(pkg + ".core.encoder.params",
                                fromlist=["compute_param_hash"])
    data = dh.decode_addon_blob(encoder_mesh.encode_obj(bpy.context))
    type_of_uuid, refs = {}, []
    for group in data:
        for o in group.get("object", []):
            type_of_uuid[o["uuid"]] = group.get("type")
            if "mesh_ref" in o:
                refs.append((o["name"], group.get("type"), o["mesh_ref"]))
    crossing = [r_ for r_ in refs if type_of_uuid.get(r_[2]) != r_[1]]
    dh.record("A_no_mesh_ref_across_types",
              not crossing and [r_[0] for r_ in refs] == ["SolidB"],
              {"refs": [(n, t, type_of_uuid.get(m)) for n, t, m in refs]})

    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.facade.engine.dispatch(dh.events.BuildPipelineRequested(
        data=data_bytes, param=param_bytes,
        data_hash=encoder_mesh.compute_data_hash(bpy.context),
        param_hash=encoder_params.compute_param_hash(bpy.context),
        message="shared_mesh_types:build",
    ))
    deadline = time.time() + 120.0
    while time.time() < deadline:
        dh.facade.engine.dispatch(dh.events.PollTick())
        dh.facade.tick()
        s = dh.facade.engine.state
        if (s.activity.name == "IDLE"
                and s.solver.name in ("READY", "RESUMABLE", "FAILED")):
            break
        time.sleep(0.3)
    solver = dh.facade.engine.state.solver.name
    dh.record("B_build_succeeds", solver == "READY",
              {"solver": solver, "server_error": dh.com.info.server_error[:600],
               "error": dh.com.info.error[:300]})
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
