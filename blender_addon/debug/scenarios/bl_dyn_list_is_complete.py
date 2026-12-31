# File: scenarios/bl_dyn_list_is_complete.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every scene setting an artist can animate is offered by ``solver.param.dyn``,
# the dynamic parameter tools, their operators and the Dynamic Parameter node,
# and a Step Size schedule made through them reaches the solver.
#
# Assertions:
#   A. ``every_animatable_setting_has_a_schedule`` -- the settings the encoder
#      samples from the timeline are the settings the dynamic parameter types
#      drive. A setting left without one is written into ``NO_SCHEDULE`` with
#      its reason, or this fails.
#   B. ``every_list_of_types_agrees`` -- the API's keys, the tools' schema, the
#      operators, the node, the panel and the keyframe list all offer the same
#      types.
#   C. ``api_keys_step_size`` -- ``dyn("step_size")`` keys the slider and the
#      payload ramps ``dt``; a step over the solver's limit writes nothing.
#   D. ``tools_and_node_key_step_size`` -- the tools, a scene profile and the
#      node each leave the same schedule.
#   E. ``the_solver_is_given_the_steps`` -- after a Transfer the session's
#      ``dyn_param.txt`` carries the ``dt`` schedule (read on the host).

from __future__ import annotations

import glob
import os
import re

from . import REPO_ROOT_POSIX
from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)
PLATFORMS = ("linux", "win32")

_BODY = r"""
import time
import traceback
import typing

result.setdefault("errors", [])
result.setdefault("checks", {})

# A setting the timeline animates that has no dynamic parameter type, each with
# the reason it needs none.
NO_SCHEDULE = {}


def imp(m):
    return __import__(pkg + m, fromlist=["x"])


try:
    dh = DriverHelpers(pkg, result)
    dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.configure_state(project_name="dyn_complete", frame_count=30)
    dh.api.solver.create_group("Cloth", "SHELL").add("Sheet")
    scene = bpy.context.scene
    state = dh.groups.get_addon_data(scene).state
    scene.frame_set(1)
    utils = imp(".core.utils")
    profile = imp(".core.profile")
    schedule = imp(".core.scene_schedule")
    anim = imp(".core.encoder.scene_anim")
    api = imp(".ops.api").solver
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    rid = [0]

    def call(tool, /, **args):
        rid[0] += 1
        payload, _raw = mcp_tool(pkg, url, tool, args, request_id=rid[0])
        return payload

    def keys(prop="step_size"):
        return sorted({int(round(p.co[0])) for c in utils.get_id_fcurves(scene)
                       if c.data_path.endswith("state." + prop)
                       for p in c.keyframe_points})

    def steps():
        # [dt at frames 1, 6, 11] as the payload gives them, or None.
        blob = dh.decode_addon_blob(dh.encoder_param.encode_param(bpy.context))
        rows = (blob.get("dyn_param") or {}).get("dt")
        if rows is None:
            return None
        rows = [(row[0], row[1][0]) for row in rows]
        out = []
        for frame in (1, 6, 11):
            t = (frame - 1) / float(scene.render.fps if state.use_scene_fps else state.frame_rate)
            value = rows[-1][1]
            if t <= rows[0][0]:
                value = rows[0][1]
            else:
                for (t0, v0), (t1, v1) in zip(rows, rows[1:]):
                    if t0 <= t <= t1:
                        value = v0 + (v1 - v0) * (t - t0) / (t1 - t0)
                        break
            out.append(round(value, 5))
        return out

    RAMP = [0.01, 0.006, 0.002]

    def check(name, fn):
        try:
            ok, details = fn()
        except Exception:
            ok, details = False, traceback.format_exc()[-1500:]
        dh.record(name, ok, details)

    def a():
        sampled = {p for spec in anim.SCENE_ANIM_KEYS.values() for p in spec["props"]}
        driven = {p for t in schedule.PARAM_FIELDS for p in schedule.param_props(t)}
        stale = sorted(set(NO_SCHEDULE) - sampled | set(NO_SCHEDULE) & driven)
        missing = sorted(sampled - driven - set(NO_SCHEDULE))
        extra = sorted(driven - sampled)
        return (not missing and not extra and not stale,
                {"missing": missing, "extra": extra, "stale": stale})

    def b():
        types = set(schedule.PARAM_FIELDS)
        ops = imp(".ui.dynamics.dyn_param_ops")
        lists = imp(".ui.dynamics.ui_lists")
        tools = imp(".mcp.handlers.dyn_params")
        nodes = imp(".nodes.facts").catalog()
        node = next(p for p in nodes.types["dynamic_parameter"].props if p.name == "param_type")
        found = {
            "api": set(imp(".ops.api.dynamics")._DYN_PARAM_KEY_MAP.values()),
            "tool_set": set(tools._DYN_PARAM_TYPES),
            "tool_schema": set(typing.get_args(tools.DynParamType)),
            "operators": {item[0] for item in ops.DYN_PARAM_ITEMS},
            "list_items": {i.identifier for i in imp(".ui.state_types").DynParamItem.bl_rna.properties["param_type"].enum_items},
            "node": set(node.choices),
            "icons": set(lists._DYN_PARAM_ICONS),
            "labels": set(lists._DYN_PARAM_LABELS),
            "list_encoder": set(imp(".core.encoder.dyn")._DYN_PARAM_SOLVER_KEYS),
            "list_keys": set(anim._LIST_SOLVER_KEYS),
            "list_migration": set(imp(".core.compat.scene_dyn_params")._LEGACY),
        }
        wrong = {k: sorted(v ^ types) for k, v in found.items() if v != types}
        return not wrong, {"differ": wrong}

    def c():
        state.step_size = 0.01
        api.param.dyn("step_size").time(11).change(0.002)
        made = (keys(), steps())
        refused = ""
        try:
            api.param.dyn("step_size").time(21).change(0.5)
        except ValueError as exc:
            refused = str(exc)
        left = keys()
        api.param.dyn("step_size").clear()
        return (made == ([1, 11], RAMP) and bool(refused) and left == [1, 11]
                and keys() == [] and steps() is None,
                {"made": made, "refused": refused, "left": left})

    def d():
        state.step_size = 0.01
        replies = [call("add_dynamic_param", param_type="STEP_SIZE"),
                   call("add_dynamic_param_keyframe", param_type="STEP_SIZE", frame=11, value=0.002)]
        listed = [[k["frame"] for k in row["keyframes"]]
                  for row in call("list_dynamic_params")["dynamic_params"]
                  if row["param_type"] == "STEP_SIZE"]
        by_tool = steps()
        saved = profile.read_scene_profile(state)
        replies.append(call("remove_dynamic_param", param_type="STEP_SIZE"))
        gone = steps()
        profile.apply_scene_profile(saved, state)
        by_profile = steps()
        replies.append(call("remove_dynamic_param", param_type="STEP_SIZE"))
        state.step_size = 0.01
        made = call("create_node_graph", name="Steps", graph={
            "nodes": [
                {"id": "k", "type": "keyframes", "values": {"keys": "1: 0.01, 11: 0.002"}},
                {"id": "d", "type": "dynamic_parameter", "props": {"param_type": "STEP_SIZE"}},
                {"id": "Setup", "type": "output"}],
            "links": [["k.value", "d.value"], ["d.scene", "Setup.scene"]]})
        applied = call("apply_node_graph", name="Steps")
        by_node = (keys(), steps())
        return (all(x.get("status") == "success" for x in replies)
                and listed == [[1, 11]] and by_tool == RAMP and gone is None
                and by_profile == RAMP and by_node == ([1, 11], RAMP),
                {"replies": replies, "listed": listed, "tool": by_tool, "profile": by_profile,
                 "made": made, "applied": applied, "node": by_node})

    check("A_every_animatable_setting_has_a_schedule", a)
    check("B_every_list_of_types_agrees", b)
    check("C_api_keys_step_size", c)
    check("D_tools_and_node_key_step_size", d)

    # E's scene: the schedule the node left, transferred and built.
    dh.connect(local_path=r"<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>,
               project_name="dyn_complete")
    imp(".mcp.decorators").get_handler_registry()["transfer_data"]["func"]({})
    deadline = time.monotonic() + 120.0
    ready = False
    while not ready and time.monotonic() < deadline:
        dh.facade.tick()
        ready = not dh.com.busy() and dh.facade.engine.state.solver.name == "READY"
        time.sleep(0.05)
    dh.record("E_the_transfer_built", ready, {"solver": dh.facade.engine.state.solver.name,
                                              "error": dh.facade.engine.state.error})
    mcp_mod.stop_mcp_server()
except Exception:
    result["errors"].append(traceback.format_exc())
"""

_CHECKS = (
    "A_every_animatable_setting_has_a_schedule",
    "B_every_list_of_types_agrees",
    "C_api_keys_step_size",
    "D_tools_and_node_key_step_size",
    "E_the_transfer_built",
)


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + ml.MCP_LIB + (
        _BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def _sent_steps(workspace: str) -> tuple[bool, dict]:
    paths = glob.glob(os.path.join(workspace, "**", "dyn_param.txt"), recursive=True)
    found = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            block = re.search(r"^\[dt\]\n((?:(?!\[).*\n?)+)", f.read(), re.M)
        if block:
            found[path] = [float(line.split()[1]) for line in block.group(1).splitlines() if line.strip()]
    ok = any(abs(v[0] - 0.01) < 1e-6 and abs(v[-1] - 0.002) < 1e-6 for v in found.values())
    return ok, {"dyn_param_files": paths, "dt": found}


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    ok, details = _sent_steps(ctx.workspace)
    checks["E_the_solver_is_given_the_steps"] = {"ok": ok, "details": details}
    for name in _CHECKS:
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
