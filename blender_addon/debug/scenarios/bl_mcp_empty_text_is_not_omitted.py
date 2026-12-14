# File: scenarios/bl_mcp_empty_text_is_not_omitted.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An optional text argument sent EMPTY names something (nothing), so it is
# refused by name; only leaving it out, or sending null, means "no value".
# Read as omitted, an empty path made save_profile write the file the scene
# binds, an empty group_uuid or vertex_group_identifier was accepted on a kind
# that refuses one, and an empty element_name made get_ui_element_status
# answer with every element for a call that named one.
#
#   A. empty_element_name_is_refused -- get_ui_element_status refuses ""
#      naming element_name; leaving it out still lists every element.
#   B. empty_profile_path_is_refused_and_writes_nothing -- list_profiles,
#      load_profile and save_profile refuse path "" naming path, and the bound
#      file is byte for byte what it was; with the path left out, the bound
#      file is the one read and written.
#   C. empty_group_and_pin_are_refused_on_other_kinds -- a SCENE profile call
#      with group_uuid "" or vertex_group_identifier "" is refused naming the
#      argument, as it is for a non-empty one; a MATERIAL call with group_uuid
#      "" is refused as a group that is not found.
#
# Drives the add-on's MCP server; never asks the solver to step.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")

_CHECKS = (
    "A_empty_element_name_is_refused",
    "B_empty_profile_path_is_refused_and_writes_nothing",
    "C_empty_group_and_pin_are_refused_on_other_kinds",
)

_DRIVER_BODY = r"""
import os
import tempfile
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    actual_port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % actual_port
    request_ids = [0]

    def call(name, arguments=None):
        request_ids[0] += 1
        payload, _raw = mcp_tool(pkg, url, name, arguments or {},
                                 request_id=request_ids[0])
        return payload

    def message(reply):
        return str(reply.get("message", reply))

    def refused_naming(reply, argument):
        return reply.get("status") == "error" and argument in message(reply)

    # A.
    everything = call("get_ui_element_status", {})
    empty = call("get_ui_element_status", {"element_name": ""})
    one = call("get_ui_element_status", {"element_name": "solver.clear_all_deformations"})
    mcp_check(result, "A_empty_element_name_is_refused",
              everything.get("status") == "success"
              and everything.get("total_operators", 0) > 10
              and refused_naming(empty, "element_name")
              and one.get("status") == "success" and one.get("total_operators") == 1,
              {"empty": empty if empty.get("status") == "error"
                        else {"total_operators": empty.get("total_operators")},
               "one": one.get("total_operators")})

    # B.
    work = tempfile.mkdtemp(prefix="ppf_empty_text_")
    path = os.path.join(work, "scene.toml")
    with open(path, "w", encoding="utf-8") as f:
        f.write("[kept]\nframe_count = 33\n")
    bound = call("save_profile", {"kind": "SCENE", "name": "first", "path": path})
    with open(path, "rb") as f:
        before = f.read()
    listed_empty = call("list_profiles", {"kind": "SCENE", "path": ""})
    loaded_empty = call("load_profile", {"kind": "SCENE", "name": "kept", "path": ""})
    saved_empty = call("save_profile", {"kind": "SCENE", "name": "second", "path": ""})
    with open(path, "rb") as f:
        after = f.read()
    listed = call("list_profiles", {"kind": "SCENE"})
    saved = call("save_profile", {"kind": "SCENE", "name": "third"})
    with open(path, "rb") as f:
        written = f.read()
    mcp_check(result, "B_empty_profile_path_is_refused_and_writes_nothing",
              bound.get("status") == "success"
              and refused_naming(listed_empty, "path")
              and refused_naming(loaded_empty, "path")
              and refused_naming(saved_empty, "path")
              and after == before
              and listed.get("status") == "success"
              and saved.get("status") == "success"
              and b"third" in written,
              {"listed": message(listed_empty), "loaded": message(loaded_empty),
               "saved": message(saved_empty), "unchanged": after == before,
               "bound_list": listed.get("status"), "bound_save": message(saved)})

    # C.
    scene_group = call("list_profiles", {"kind": "SCENE", "group_uuid": ""})
    load_pin = call("load_profile", {"kind": "SCENE", "name": "first",
                                     "vertex_group_identifier": ""})
    save_group = call("save_profile", {"kind": "CONNECTION", "name": "x",
                                       "group_uuid": ""})
    clear_group = call("clear_profile_path", {"kind": "SCENE", "group_uuid": ""})
    material = call("list_profiles", {"kind": "MATERIAL", "group_uuid": ""})
    mcp_check(result, "C_empty_group_and_pin_are_refused_on_other_kinds",
              refused_naming(scene_group, "group_uuid")
              and refused_naming(load_pin, "vertex_group_identifier")
              and refused_naming(save_group, "group_uuid")
              and refused_naming(clear_group, "group_uuid")
              and material.get("status") == "error"
              and "not found" in message(material),
              {"scene_group": message(scene_group), "load_pin": message(load_pin),
               "save_group": message(save_group), "clear": message(clear_group),
               "material": message(material)})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""

_DRIVER_TEMPLATE = ml.MCP_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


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
