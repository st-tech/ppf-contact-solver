# File: addon_ops.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Reload server lifecycle operators.

from ..i18n.text import iface_
from bpy.types import Operator  # pyright: ignore

from ..models.groups import get_addon_data


# [node] none: developer reload tooling
# [feature] op:addon.start_reload_server
class ADDON_OT_StartReloadServer(Operator):
    """Start the addon reload server."""

    bl_idname = "addon.start_reload_server"
    bl_label = "Start Reload Server"

    def execute(self, context):
        from ..core.reload_server import start_reload_server

        state = get_addon_data(context.scene).state

        try:
            start_reload_server(state.reload_port)
            # [feature] msg:ADDON_OT_StartReloadServer.reload_server_started_on_port
            self.report(
                {"INFO"},
                iface_("Reload server started on port {port}").format(
                    port=state.reload_port
                ),
            )
        except Exception as e:
            # [feature] msg:ADDON_OT_StartReloadServer.failed_to_start_reload_server
            self.report(
                {"ERROR"},
                iface_("Failed to start reload server: {error}").format(error=e),
            )
            return {"CANCELLED"}

        return {"FINISHED"}


# [node] none: developer reload tooling
# [feature] op:addon.stop_reload_server
class ADDON_OT_StopReloadServer(Operator):
    """Stop the addon reload server."""

    bl_idname = "addon.stop_reload_server"
    bl_label = "Stop Reload Server"

    def execute(self, context):
        from ..core.reload_server import stop_reload_server

        try:
            stop_reload_server()
            # [feature] msg:ADDON_OT_StopReloadServer.reload_server_stopped
            self.report({"INFO"}, iface_("Reload server stopped"))
        except Exception as e:
            # [feature] msg:ADDON_OT_StopReloadServer.failed_to_stop_reload_server
            self.report(
                {"ERROR"},
                iface_("Failed to stop reload server: {error}").format(error=e),
            )
            return {"CANCELLED"}

        return {"FINISHED"}


# [node] none: developer reload tooling
# [feature] op:addon.trigger_reload
class ADDON_OT_TriggerReload(Operator):
    """Trigger addon reload immediately."""

    bl_idname = "addon.trigger_reload"
    bl_label = "Trigger Reload"

    def execute(self, context):
        from ..core.reload_server import trigger_reload_now

        try:
            trigger_reload_now()
            # [feature] msg:ADDON_OT_TriggerReload.add_on_reload_triggered
            self.report({"INFO"}, iface_("Add-on reload triggered"))
        except Exception as e:
            # [feature] msg:ADDON_OT_TriggerReload.failed_to_trigger_reload
            self.report(
                {"ERROR"},
                iface_("Failed to trigger reload: {error}").format(error=e),
            )
            return {"CANCELLED"}

        return {"FINISHED"}


# [node] none: developer reload tooling
# [feature] op:addon.trigger_full_reload
class ADDON_OT_TriggerFullReload(Operator):
    """Full addon reload — splits disable and enable across event-loop
    ticks so Blender rebuilds RNA for classes with nested CollectionProperty
    bindings. Use this when a PropertyGroup schema change doesn't appear
    after the regular reload."""

    bl_idname = "addon.trigger_full_reload"
    bl_label = "Trigger Full Reload"

    def execute(self, context):
        from ..core.reload_server import trigger_full_reload_now

        try:
            trigger_full_reload_now()
            # [feature] msg:ADDON_OT_TriggerFullReload.add_on_full_reload_triggered
            self.report({"INFO"}, iface_("Add-on full reload triggered"))
        except Exception as e:
            # [feature] msg:ADDON_OT_TriggerFullReload.failed_to_trigger_full_reload
            self.report(
                {"ERROR"},
                iface_("Failed to trigger full reload: {error}").format(error=e),
            )
            return {"CANCELLED"}

        return {"FINISHED"}


classes = [
    ADDON_OT_StartReloadServer,
    ADDON_OT_StopReloadServer,
    ADDON_OT_TriggerReload,
    ADDON_OT_TriggerFullReload,
]
