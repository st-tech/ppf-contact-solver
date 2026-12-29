# File: scenarios/bl_ease_in.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Ease In: cloth cut from a flat pattern that starts past its Strain Limit
# draws in to its cut size over the first frames.
#
# One 6 x 4 grid in a SHELL group, placed 30% longer than its pattern along Y,
# under a 5% Strain Limit, in zero gravity.
#
#   A. offered_for_a_pattern_only: off by default; the tool refuses it on a
#      group with no flat pattern or no Strain Limit, then sets it.
#   B. sent_where_it_acts: the parameters carry it, and carry 0 while the limit
#      or the pattern is off.
#   C. refusals: Transfer refuses the start with Ease In off and names it, a
#      start over 50% with it on, and Ease In beside plasticity, a shape-key
#      rest shape or a keyframed shrink. Check Start Pose agrees with it.
#   D. arrives_at_the_pattern: the solve starts, and the cloth ends at its
#      pattern's length.
#   E. held_open_is_told: pinned at both ends it cannot arrive. The status
#      counts its triangles, the panel shows the count while the run goes on,
#      and warns once it has ended. After a run that was stopped it is silent.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

# The solve is real: the emulator has no elasticity.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

FRAME_COUNT = 24
NX, NY, STEP = 4, 6, 0.1
STRETCH = 1.3


def grid(name, at):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(
        [(i * STEP, k * STEP * STRETCH, 0.0) for k in range(NY) for i in range(NX)], [],
        [(k * NX + i, k * NX + i + 1, (k + 1) * NX + i + 1, (k + 1) * NX + i)
         for k in range(NY - 1) for i in range(NX - 1)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = at
    layer = mesh.uv_layers.new(name="Pattern")
    for loop in mesh.loops:
        k, i = divmod(loop.vertex_index, NX)
        layer.uv[loop.index].vector = (i * STEP, k * STEP)
    return obj


def length(points):
    return float(np.linalg.norm(points[(NY - 1) * NX:].mean(axis=0) - points[:NX].mean(axis=0)))


def refusal(call):
    try:
        call()
    except Exception as exc:
        return str(exc)
    return ""


try:
    dh = DriverHelpers(pkg, result)
    encoder = __import__(pkg + ".core.encoder", fromlist=["prepare_upload"])
    group_tools = __import__(pkg + ".mcp.handlers.group", fromlist=["set_group_material_properties"])
    write = getattr(group_tools.set_group_material_properties, "__wrapped__",
                    group_tools.set_group_material_properties)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    piece, other = grid("Sheet", (0.0, 0.0, 0.0)), grid("Other", (3.0, 0.0, 0.0))
    other.shape_key_add(name="Basis")
    other.shape_key_add(name="Wide", from_mix=False)

    dh.save_blend(PROBE_DIR, "ease_in.blend")
    root = dh.configure_state(project_name="ease_in", frame_count=FRAME_COUNT)
    root.state.gravity_3d = (0.0, 0.0, 0.0)
    solver = dh.api.solver
    cloth, beside = solver.create_group("Cloth", "SHELL"), solver.create_group("Beside", "SHELL")
    cloth.add(piece.name)
    beside.add(other.name)

    def raw(name):
        return next(g for g in dh.groups.iterate_active_object_groups(scene) if g.name == name)

    def rest(group, obj, source, **values):
        solver.set_rest_shape_source(group_uuid=group.uuid, object_name=obj.name, source=source, **values)

    def ease(value):
        return write(group_uuid=cloth.uuid, properties={"ease_in": value})

    # ----- A ------------------------------------------------------
    default = raw("Cloth").ease_in
    cloth.param.enable_strain_limit = True
    cloth.param.strain_limit_percent = 5.0
    no_pattern = refusal(lambda: ease(True))
    rest(cloth, piece, "UV_PATTERN", pattern_uv_map="Pattern")
    cloth.param.enable_strain_limit = False
    no_limit = refusal(lambda: ease(True))
    cloth.param.enable_strain_limit = True
    held = raw("Cloth").ease_in
    ease(True)
    dh.record("A_offered_for_a_pattern_only",
              default is False and held is False and raw("Cloth").ease_in is True
              and "flat pattern" in no_pattern and "enable_strain_limit" in no_limit,
              {"no_pattern": no_pattern, "no_limit": no_limit})

    # ----- B ------------------------------------------------------
    def sent():
        found = DriverHelpers.decode_addon_blob(encoder.prepare_upload(bpy.context)[1])
        seen = []

        def walk(node):
            if isinstance(node, dict):
                if "ease-rest-shape" in node:
                    seen.append(float(node["ease-rest-shape"]))
                for v in node.values():
                    walk(v)
            elif isinstance(node, (list, tuple)):
                for v in node:
                    walk(v)
        walk(found)
        return sorted(seen)

    on = sent()
    cloth.param.enable_strain_limit = False
    limit_off = sent()
    cloth.param.enable_strain_limit = True
    raw("Cloth").strain_limit_percent = 40.0
    rest(cloth, piece, "INITIAL")
    pattern_off = sent()
    rest(cloth, piece, "UV_PATTERN", pattern_uv_map="Pattern")
    raw("Cloth").strain_limit_percent = 5.0
    dh.record("B_sent_where_it_acts",
              on == [0.0, 1.0] and limit_off == pattern_off == [0.0, 0.0],
              {"on": on, "limit_off": limit_off, "pattern_off": pattern_off})

    # ----- C ------------------------------------------------------
    def upload():
        encoder.prepare_upload(bpy.context)

    def over():
        return len(dh.api.solver.check_start_pose()["over_strain"])

    said = {}
    ease(False)
    said["off"] = refusal(upload)
    found = [over()]
    ease(True)
    found.append(over())
    rest(cloth, piece, "UV_PATTERN", pattern_uv_map="Pattern", pattern_scale=0.8)
    said["far"] = refusal(upload)
    found.append(over())
    rest(cloth, piece, "UV_PATTERN", pattern_uv_map="Pattern", pattern_scale=1.0)
    near = raw("Beside")
    near.enable_plasticity = True
    said["plasticity"] = refusal(upload)
    notes = [n["text"] for n in getattr(
        group_tools.get_group_material_properties, "__wrapped__",
        group_tools.get_group_material_properties)(group_uuid=cloth.uuid)["notes"]]
    near.enable_plasticity = False
    rest(beside, other, "SHAPE_KEY_MIX")
    said["shape_keys"] = refusal(upload)
    rest(beside, other, "INITIAL")
    near.keyframe_insert("shrink_x", frame=1)
    said["shrink"] = refusal(upload)
    near.keyframe_delete("shrink_x", frame=1)
    clean = refusal(upload)
    words = {"off": "Turn on Ease In", "far": "too far from its flat pattern to ease in",
             "plasticity": "has Plasticity", "shape_keys": "shape-key mix", "shrink": "has Ease In on while"}
    dh.record("C_refusals",
              all(words[k] in said[k] for k in words) and not clean and found == [1, 0, 1]
              and any("Plasticity in 'Beside'" in n for n in notes),
              {"said": said, "clean": clean, "start_check": found, "notes": notes})

    # ----- D ------------------------------------------------------
    def status():
        tools = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"]).get_handler_registry()
        return tools["get_remote_status"]["func"]({})

    beside.delete()
    data_bytes, param_bytes, _d, _h = encoder.prepare_upload(bpy.context)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "ease_in:build", timeout=120.0)
    dh.run_and_wait(timeout=120.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()
    poses = dh.read_pc2(dh.find_pc2_for(piece))
    cut = (NY - 1) * STEP
    lengths = [round(length(p), 5) for p in poses]
    left = status().get("rest_easing", "absent")
    dh.record("D_arrives_at_the_pattern",
              abs(lengths[0] - STRETCH * cut) < 1e-4 and abs(lengths[-1] - cut) < 0.01 * cut
              and len(poses) >= FRAME_COUNT and left is None,
              {"lengths": lengths, "cut": cut, "left": left, "solver": dh.facade.engine.state.solver.name})

    # ----- E ------------------------------------------------------
    main_panel = __import__(pkg + ".ui.main_panel", fromlist=["easing_line"])
    line = lambda: main_panel.easing_line(dh.com.response)
    piece.vertex_groups.new(name="Ends").add(
        list(range(NX)) + list(range((NY - 1) * NX, NY * NX)), 1.0, "REPLACE")
    cloth.create_pin(piece.name, "Ends")
    data_bytes, param_bytes, _d, _h = encoder.prepare_upload(bpy.context)
    dh.build_and_wait(data_bytes, param_bytes, "ease_in:held", timeout=120.0)
    before = line()
    seen, tick = [], dh.facade.tick

    def watching(*args, **kw):
        out = tick(*args, **kw)
        if line() and line() not in seen:
            seen.append(line())
        return out
    dh.facade.tick = watching
    dh.run_and_wait(timeout=120.0)
    dh.facade.tick = tick
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    told, end = status()["rest_easing"], line()
    answer = dict(dh.com.response)
    cut_short = main_panel.easing_line({**answer, "frame": answer["frame"] - 3})
    failed = main_panel.easing_line({**answer, "status": "FAILED"})
    dh.record("E_held_open_is_told",
              before is None and told and told["waiting"] == (NX - 1) * (NY - 1) * 2
              and 0.2 < told["worst_stretch"] < 0.5
              and any(s[0] == "INFO" and "left" in s[1] for s in seen)
              and end is not None and end[0] == "ERROR" and "unfinished" in end[1]
              and cut_short is None and failed is None,
              {"before": before, "during": seen, "told": told, "end": end, "status": answer.get("status"),
               "frame": answer.get("frame"), "scene_info": answer.get("scene_info")})

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
