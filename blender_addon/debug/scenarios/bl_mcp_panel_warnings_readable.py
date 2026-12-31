# File: scenarios/bl_mcp_panel_warnings_readable.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The warning lines the Backend Communicator and Solver panels draw from the
# state of the scene are readable over MCP, not only on connect or transfer.
#
# Background: the Connection box draws "Path cannot contain X" under the path
# field of the server type in play and "Project name should not contain
# spaces or special characters" under the Project Name field, and the Solver
# panel draws "No dynamics to simulate". get_connection_settings said it
# reported the panel's warning lines but carried neither of the first two,
# set_scene_parameters stored a project name the panel warns about without a
# word, and transfer_data on a scene with no dynamics said only "operator
# conditions not met".
#
# Assertions:
#   A. ``path_warning_names_the_field_of_the_type`` -- a control character in
#      the SSH key is a warning of get_connection_settings while the type is
#      CUSTOM or DOCKER_SSH (the types that draw the key), not for COMMAND
#      (which does not), and the remote path warns under its own name; the
#      warning is gone once the path is clean.
#   B. ``project_name_warning_is_reported`` -- a project name with a space is
#      a warning of get_connection_settings and of the set_scene_parameters
#      reply that wrote it, and a valid one is neither.
#   C. ``transfer_without_dynamics_says_so`` (and update_params) on a scene with
#      no dynamics refuses with the panel's line.
#   D. ``debug_panel_properties_are_in_the_debug_category`` -- the Debug panel's
#      reload port and migration result are reported under "debug", as its
#      other fields are.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def warnings():
        return tool("get_connection_settings").get("warnings")

    # ----- A. a path the Connect gate refuses ---------------------------------
    bad = "bad\x01key"
    tool("set_connection_settings", {"settings": {
        "server_type": "CUSTOM", "key_path": bad, "ssh_remote_path": "/ok"}})
    custom = warnings()
    tool("set_connection_settings", {"settings": {"server_type": "DOCKER_SSH"}})
    docker_ssh = warnings()
    tool("set_connection_settings", {"settings": {"server_type": "COMMAND"}})
    command = warnings()
    tool("set_connection_settings", {"settings": {
        "server_type": "CUSTOM", "ssh_remote_path": "/bad\x02path"}})
    remote = warnings()
    tool("set_connection_settings", {"settings": {
        "key_path": "/clean/key", "ssh_remote_path": "/clean"}})
    clean = warnings()
    dh.record(
        "A_path_warning_names_the_field_of_the_type",
        any(w.startswith("key_path") for w in custom)
        and any(w.startswith("key_path") for w in docker_ssh)
        and not any("key_path" in w for w in command)
        and any(w.startswith("ssh_remote_path") for w in remote)
        and clean == [],
        {"custom": custom, "docker_ssh": docker_ssh, "command": command,
         "remote": remote, "clean": clean})

    # ----- B. a project name the panel warns about ------------------------------
    named = tool("set_scene_parameters", {"project_name": "two words"})
    plain = tool("set_scene_parameters", {"project_name": "two_words"})
    bad_name = [w for w in warnings() if w.startswith("Project name")]
    tool("set_scene_parameters", {"project_name": "two words"})
    listed = [w for w in warnings() if w.startswith("Project name")]
    dh.record(
        "B_project_name_warning_is_reported",
        named.get("status") == "success" and len(named.get("warnings", [])) == 1
        and plain.get("warnings") == [] and bad_name == [] and len(listed) == 1,
        {"named": named, "plain": plain, "listed": listed})
    tool("set_scene_parameters", {"project_name": "two_words"})

    # ----- C. nothing to transfer ------------------------------------------------
    refused = tool("transfer_data")
    dh.record(
        "C_transfer_without_dynamics_says_so",
        refused.get("status") != "success"
        and "No dynamics to simulate" in str(refused),
        {"refused": refused})
    refused = tool("update_params")
    dh.record(
        "C_update_params_without_dynamics_says_so",
        refused.get("status") != "success"
        and "No dynamics to simulate" in str(refused),
        {"refused": refused})

    # ----- D. the Debug panel's own fields ---------------------------------------
    seen = {}
    for name in ("state_reload_port", "state_uuid_migration_result"):
        entry = tool("get_ui_element_status", {"element_type": "property",
                                               "element_name": name})
        props_seen = entry.get("elements", {}).get("properties", [])
        seen[name] = [p.get("category") for p in props_seen]
    dh.record("D_debug_panel_properties_are_in_the_debug_category",
              all(v == ["debug"] for v in seen.values()), seen)

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
