# File: scenarios/bl_connection_settings_lock_while_connecting.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The panel's connection fields and the connection profile operators follow
# the lock the MCP tools and the scripting API apply: no change while a
# connection is up or being made.
#
# Background: the panel disabled the Connection fields and the profile row
# only once connected, so while connecting the server type could still be
# changed, which set_connection_settings refuses then; the connection came up
# on the type captured at Connect while the panel named another. Open Profile
# and Reload Profile had no poll, so a script applied a profile, rewriting the
# server type, even over a live connection.
#
#   A. fields_follow_lock: in each phase (offline, connecting, online) the
#      server type field the panel draws is editable exactly when
#      get_connection_settings reports it editable.
#   B. profile_ops_follow_lock: the polls of Open Profile and Reload Profile
#      agree with the same lock in each phase.
#   C. reload_refused_online: Reload Profile run from a script over a live
#      connection leaves the server type as it was.
#
# Pure UI scenario: no server, no solver. The engine's phase is staged and put
# back afterward.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, tempfile, traceback
from dataclasses import replace as _replace
result.setdefault("errors", [])
result.setdefault("checks", {})


class _Layout:
    # Records each prop() with whether its layout and every parent are
    # enabled, without a real Blender UILayout.
    def __init__(self, parent=None, log=None):
        self.parent = parent
        self.enabled = True
        self.log = log if log is not None else []

    def _open(self):
        node = self
        while node is not None:
            if not node.enabled:
                return False
            node = node.parent
        return True

    def _child(self, *a, **kw):
        return _Layout(self, self.log)

    row = column = box = split = _child

    def prop(self, data, name, *a, **kw):
        self.log.append((name, self._open()))

    def operator(self, *a, **kw):
        return type("_Op", (), {})()

    def operator_menu_enum(self, *a, **kw):
        return self.operator()

    def label(self, *a, **kw):
        pass

    def separator(self, *a, **kw):
        pass

    def template_list(self, *a, **kw):
        pass


class _PanelSelf:
    def __init__(self, layout):
        self.layout = layout


try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    groups = imp(".models.groups")
    main_panel = imp(".ui.main_panel")
    conn_ops = imp(".ui.connection_ops")
    mcp_conn = imp(".mcp.handlers.connection")
    engine = facade.engine
    root = groups.get_addon_data(bpy.context.scene)
    props = root.ssh_state
    root.state.show_connection = True
    saved_type = props.server_type
    props.server_type = "CUSTOM"
    Phase = type(engine.state.phase)

    def staged(phase, fn):
        saved = engine.state
        with engine._lock:
            engine._state = _replace(saved, phase=phase)
        try:
            return fn()
        finally:
            with engine._lock:
                engine._state = saved

    def mcp_editable():
        return mcp_conn._connection_setting_lock("server_type") is None

    def drawn_editable():
        layout = _Layout()
        main_panel.MAIN_PT_RemotePanel.draw(_PanelSelf(layout), bpy.context)
        return [open_ for name, open_ in layout.log if name == "server_type"]

    def polls():
        # An operator with no poll runs in every phase.
        def poll(cls):
            fn = getattr(cls, "poll", None)
            return True if fn is None else bool(fn(bpy.context))
        return (poll(conn_ops.REMOTE_OT_OpenProfile),
                poll(conn_ops.REMOTE_OT_ReloadProfile))

    phases = ("OFFLINE", "CONNECTING", "ONLINE")
    fields, ops = {}, {}
    for name in phases:
        ph = getattr(Phase, name)
        fields[name] = staged(ph, lambda: (drawn_editable(), mcp_editable()))
        ops[name] = staged(ph, lambda: (polls(), mcp_editable()))
    result["checks"]["A_fields_follow_lock"] = {
        "ok": all(drawn == [lock] for drawn, lock in fields.values()),
        "details": {k: list(v) for k, v in fields.items()},
    }
    result["checks"]["B_profile_ops_follow_lock"] = {
        "ok": all(p == (lock, lock) for p, lock in ops.values()),
        "details": {k: list(v) for k, v in ops.items()},
    }

    path = os.path.join(tempfile.mkdtemp(), "connection_profile.toml")
    with open(path, "w") as handle:
        handle.write('[Remote]\ntype = "SSH"\nhost = "rig.invalid"\n')
    props.profile_path = path
    props.profile_selection = "Remote"

    def reload_online():
        try:
            bpy.ops.ssh.reload_profile()
        except RuntimeError:
            pass
        return props.server_type

    props.server_type = "LINUX_NATIVE"
    after = staged(Phase.ONLINE, reload_online)
    result["checks"]["C_reload_refused_online"] = {
        "ok": after == "LINUX_NATIVE",
        "details": {"server_type_after": after},
    }
    props.profile_path = ""
    props.server_type = saved_type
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
