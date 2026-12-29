# File: mcp_ops.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP server start/stop operators.

from ..i18n.text import iface_
from bpy.types import Operator  # pyright: ignore

from ..core.utils import redraw_all_areas
from ..models.groups import get_addon_data


# [node] none: the MCP server's own switch
# [feature] op:mcp.start_server
class MCP_OT_StartServer(Operator):
    """Start the MCP server."""

    bl_idname = "mcp.start_server"
    bl_label = "Start MCP Server on Local"

    def execute(self, context):
        from ..mcp.mcp_server import get_mcp_server, is_mcp_running, start_mcp_server

        try:
            state = get_addon_data(context.scene).state
            start_mcp_server(state.mcp_port)

            if is_mcp_running():
                # start() listens on the Port asked for or raises: a taken
                # port is refused, never swapped for another.
                # [feature] msg:MCP_OT_StartServer.mcp_server_started_successfully_on_port
                self.report(
                    {"INFO"},
                    iface_("MCP server started successfully on port {actual_port}").format(
                        actual_port=get_mcp_server().port
                    ),
                )
                if get_mcp_server().ipv6_note:
                    self.report({"WARNING"}, get_mcp_server().ipv6_note)
            else:
                # [feature] msg:MCP_OT_StartServer.failed_to_start_mcp_server_unknown
                self.report({"ERROR"}, iface_("Failed to start MCP server - unknown error"))
                return {"CANCELLED"}

            redraw_all_areas(context)
            return {"FINISHED"}

        except Exception as e:
            error_msg = str(e)
            if "port" in error_msg.lower():
                # [feature] msg:MCP_OT_StartServer.port_conflict_try_reloading_the_addon
                self.report(
                    {"ERROR"},
                    iface_(
                        "Port conflict: {error}. Try reloading the addon or using a different port."
                    ).format(error=error_msg),
                )
            else:
                # [feature] msg:MCP_OT_StartServer.failed_to_start_mcp_server
                self.report(
                    {"ERROR"},
                    iface_("Failed to start MCP server: {error}").format(error=error_msg),
                )
            return {"CANCELLED"}


# [node] none: the MCP server's own switch
# [feature] op:mcp.stop_server
class MCP_OT_StopServer(Operator):
    """Stop the MCP server."""

    bl_idname = "mcp.stop_server"
    bl_label = "Stop MCP Server"

    def execute(self, context):
        from ..mcp.mcp_server import is_mcp_running, stop_mcp_server

        try:
            if not is_mcp_running():
                # [feature] msg:MCP_OT_StopServer.mcp_server_is_not_running
                self.report({"INFO"}, iface_("MCP server is not running"))
                return {"FINISHED"}

            stop_mcp_server()

            if not is_mcp_running():
                # [feature] msg:MCP_OT_StopServer.mcp_server_stopped_successfully
                self.report({"INFO"}, iface_("MCP server stopped successfully"))
            else:
                # [feature] msg:MCP_OT_StopServer.mcp_server_may_still_be_running
                self.report(
                    {"WARNING"},
                    iface_("MCP server may still be running - check console for details"),
                )

            redraw_all_areas(context)
            return {"FINISHED"}

        except Exception as e:
            # [feature] msg:MCP_OT_StopServer.error_stopping_mcp_server
            self.report({"ERROR"}, iface_("Error stopping MCP server: {error}").format(error=e))
            return {"CANCELLED"}


classes = [
    MCP_OT_StartServer,
    MCP_OT_StopServer,
]
