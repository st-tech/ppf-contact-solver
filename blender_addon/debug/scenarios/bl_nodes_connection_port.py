# File: scenarios/bl_nodes_connection_port.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The solver server's port is docker_port for every connection type, so a
# Connection node of every type offers it, and a connect lists it.
#
#   A. every_type_offers_the_server_port: Add Setting on each server type.
#   B. a_connect_step_shows_the_port: what Run Actions asks about lists it.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_every_type_offers_the_server_port", "B_a_connect_step_shows_the_port")

_DRIVER_BODY = r"""
try:
    types = ("CUSTOM", "COMMAND", "DOCKER", "DOCKER_SSH", "DOCKER_SSH_COMMAND",
             "WIN_NATIVE", "MAC_NATIVE", "LINUX_NATIVE")
    must("create_node_graph", name="Reach", graph={"nodes": [
        {"id": f"C{i}", "type": "connection", "values": {"server_type": t}}
        for i, t in enumerate(types)] + [{"id": "Setup", "type": "output"}], "links": []})
    nodes = bpy.data.node_groups["Reach"].nodes
    offered = {t: [s.name for s in nodes[f"C{i}"].addable()] for i, t in enumerate(types)}
    record("A_every_type_offers_the_server_port",
           all("docker_port" in names for names in offered.values()),
           {t: "docker_port" in names for t, names in offered.items()})

    must("create_node_graph", name="Start", graph={"nodes": [
        {"id": "Link", "type": "connection",
         "values": {"server_type": "LINUX_NATIVE", "linux_native_path": "/opt/solver", "docker_port": 9095}},
        {"id": "Connect", "type": "action", "props": {"tool": "connect"}},
        {"id": "Setup", "type": "output"}],
        "links": [["Link.scene", "Setup.scene"], ["Connect.then", "Setup.actions"]]})
    must("apply_node_graph", name="Start")
    actions = __import__(pkg + ".nodes.actions", fromlist=["x"])
    used = actions._Connection(bpy.context.scene)._used()
    record("B_a_connect_step_shows_the_port", "docker_port: 9095" in used, {"used": used})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
