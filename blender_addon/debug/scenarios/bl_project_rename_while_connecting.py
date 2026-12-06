# File: scenarios/bl_project_rename_while_connecting.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Project Name typed in the panel while a connection is still being made
# is the name the connection comes up on.
#
# Background: the field's update switched the connection only once it was
# online, so a rename typed while connecting did nothing at all. The
# connection came up on the name captured at Connect, its status and Scene
# Info were the old project's, and the panel field named another project
# until the next Transfer. The same rename through MCP
# ``set_scene_parameters`` handed the runner the new name, so the two paths
# disagreed, and it handed it an invalid one as well, which Transfer's check
# that the connection names the panel's project then let through.
#
#   A. rename_while_connecting_is_used: with Connect held part way, writing
#      the field hands the runner the new name, and once the connection is
#      online the runner, and the status query it sends, name the new
#      project.
#   B. mcp_invalid_rename_while_connecting_refused: an invalid name sent
#      through MCP while connecting is left for Transfer to refuse by name,
#      as it is once connected; it is not handed to the runner, which Connect
#      never gives an invalid name.
#
# No server, no solver: the real reducer, facade and runner, with the
# backend factory replaced by a stub held at a gate.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import threading, time, traceback
import bpy
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    stm = imp(".core.state")
    er = imp(".core.effect_runner")
    groups = imp(".models.groups")
    engine, runner, com = facade.engine, facade.runner, facade.communicator
    state = groups.get_addon_data(bpy.context.scene).state

    class _Stub:
        backend_type = "mac_native"
        server_port = 9090

        def __init__(self):
            self.queried = []

        @property
        def current_directory(self):
            return "/tmp/_rig_rename_connecting"

        def query(self, request, project, chunk):
            self.queried.append(project)
            return ({}, False)

        def exec_command(self, *args, **kwargs):
            raise RuntimeError("stub")

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    gate = threading.Event()
    entered = threading.Event()
    stub = _Stub()

    def _held_factory(backend_type, config):
        entered.set()
        gate.wait(5.0)
        return stub

    def settle(cond, limit=5.0):
        end = time.monotonic() + limit
        while time.monotonic() < end:
            facade.tick()
            if cond():
                return True
            time.sleep(0.02)
        facade.tick()
        return cond()

    def connect_with_rename(rename):
        gate.clear()
        entered.clear()
        stub.queried.clear()
        state.project_name = "rig-conn-old"
        com.set_project_name(state.project_name)
        com.connect_mac_native("/tmp/_rig_rename_connecting")
        held = entered.wait(3.0)
        connecting = com.is_connecting()
        rename()
        gate.set()
        online = settle(lambda: com.is_connected())
        queried = settle(lambda: bool(stub.queried))
        return held and connecting and online and queried

    def disconnect():
        com.disconnect()
        settle(lambda: not com.is_connected() and not com.is_connecting(), 2.0)

    saved_factory = er.create_backend
    saved_field = state.project_name
    er.create_backend = _held_factory
    try:
        def field_rename():
            state.project_name = "rig-conn-new"
        up = connect_with_rename(field_rename)
        result["checks"]["A_rename_while_connecting_is_used"] = {
            "ok": bool(up and com.project_name == "rig-conn-new"
                       and stub.queried[-1] == "rig-conn-new"),
            "details": {"up": up, "runner_after": com.project_name,
                        "queried": list(stub.queried)},
        }
        disconnect()

        remote = imp(".mcp.handlers.remote")
        solver_ui = imp(".ui.solver")

        def mcp_rename():
            remote.set_scene_parameters({"project_name": "bad name"})
        up = connect_with_rename(mcp_rename)
        refusal = solver_ui._check_project_name_sync(bpy.context)
        result["checks"]["B_mcp_invalid_rename_while_connecting_refused"] = {
            "ok": bool(up and com.project_name == "rig-conn-old"
                       and stub.queried[-1] == "rig-conn-old" and refusal),
            "details": {"up": up, "runner_after": com.project_name,
                        "queried": list(stub.queried), "refusal": refusal},
        }
    finally:
        gate.set()
        er.create_backend = saved_factory
        disconnect()
        engine.reset()
        state.project_name = saved_field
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
