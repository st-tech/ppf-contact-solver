# File: scenarios/bl_open_profile_rechecks_lock.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Open Profile, confirmed in its file browser after a connection came up,
# leaves the connection settings alone.
#
# Background: Blender asks an operator's poll before it opens the file
# browser, not when the browser's Accept runs execute. Open Profile's poll is
# the connection settings lock (no change while a connection is up or being
# made), but its execute did not ask again, so a browser opened while offline
# and accepted after Connect applied the file's first entry over the live
# connection, rewriting the server type the connection was made with.
#
#   A. accept_after_connect_refused: with the browser opened offline and the
#      engine online when Accept runs, the server type and the profile path
#      are as they were.
#   B. accept_offline_applies: the same browser accepted while still offline
#      applies the entry, as before.
#
# Pure UI scenario: no server, no solver. The engine's phase is staged and put
# back afterward. Needs Blender's event loop: the file browser opens on a
# later tick.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

# Left out where Blender runs --background (the Windows CI leg): its driver defines DEFERRED, answered from Blender's event loop.
NEEDS_EVENT_LOOP = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, tempfile, time, traceback
from dataclasses import replace as _replace
result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(m):
    return __import__(pkg + m, fromlist=["x"])


facade = imp(".core.facade")
groups = imp(".models.groups")
engine = facade.engine
Phase = type(engine.state.phase)
props = groups.get_addon_data(bpy.context.scene).ssh_state
saved_state = engine.state

profile_dir = tempfile.mkdtemp(prefix="ppf_open_profile_")
profile_path = os.path.join(profile_dir, "connection_profile.toml")
with open(profile_path, "w", encoding="utf-8") as f:
    f.write('[Remote]\ntype = "SSH"\nhost = "profile-host"\n')


def set_phase(phase):
    current = engine.state
    with engine._lock:
        engine._state = _replace(current, phase=phase)


def open_browser():
    props.profile_path = ""
    props.server_type = "LINUX_NATIVE"
    props.host = ""
    win = bpy.context.window_manager.windows[0]
    area = win.screen.areas[0]
    with bpy.context.temp_override(window=win, area=area):
        return sorted(bpy.ops.ssh.open_profile(
            "INVOKE_DEFAULT", filepath=profile_path))


def accept():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type != "FILE_BROWSER":
                continue
            region = [rg for rg in area.regions if rg.type == "WINDOW"][0]
            with bpy.context.temp_override(window=win, area=area, region=region):
                return sorted(bpy.ops.file.execute())
    return None


def browser_area():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "FILE_BROWSER":
                return area
    return None


# The browser is a window of its own, opened on a later tick, and Blender lists
# its folder after that. Accepting a browser still being opened or listed ends
# Blender (SIGSEGV on a loaded host, where the fixed half second was not
# enough), so the Accept waits until the browser is there and has been there
# for a settle time, up to a deadline; a browser that never comes is a failed
# check, not a crash.
SETTLE_S = 1.0
DEADLINE_S = 30.0


def browser_settled(state):
    now = time.monotonic()
    if browser_area() is None:
        state["seen"] = None
        return now - state["since"] > DEADLINE_S
    if state["seen"] is None:
        state["seen"] = now
    return now - state["seen"] >= SETTLE_S


def snapshot():
    return {"server_type": props.server_type, "host": props.host,
            "profile_path": props.profile_path}


step = {"n": 0, "invoked": None, "accepted": None, "seen": None, "since": 0.0}


def DEFERRED():
    # The browser opens, and its Accept runs execute, each on a later tick.
    step["n"] += 1
    try:
        if step["n"] == 1:
            step["invoked"] = open_browser()
            step.update(seen=None, since=time.monotonic())
            return 0.5
        if step["n"] in (2, 4) and not browser_settled(step):
            step["n"] -= 1
            return 0.2
        if step["n"] == 2:
            set_phase(Phase.ONLINE)
            step["accepted"] = accept()
            return 0.5
        if step["n"] == 3:
            set_phase(saved_state.phase)
            after = snapshot()
            result["checks"]["A_accept_after_connect_refused"] = {
                "ok": step["invoked"] == ["RUNNING_MODAL"]
                and step["accepted"] == ["FINISHED"]
                and after == {"server_type": "LINUX_NATIVE", "host": "",
                              "profile_path": ""},
                "details": {"invoked": step["invoked"],
                            "accepted": step["accepted"], "after": after},
            }
            step["invoked"] = open_browser()
            step.update(seen=None, since=time.monotonic())
            return 0.5
        if step["n"] == 4:
            step["accepted"] = accept()
            return 0.5
        if step["n"] == 5:
            after = snapshot()
            result["checks"]["B_accept_offline_applies"] = {
                "ok": step["invoked"] == ["RUNNING_MODAL"]
                and step["accepted"] == ["FINISHED"]
                and after["server_type"] == "CUSTOM"
                and after["host"] == "profile-host"
                and after["profile_path"] == profile_path,
                "details": {"invoked": step["invoked"],
                            "accepted": step["accepted"], "after": after},
            }
            props.profile_path = ""
            props.server_type = "LINUX_NATIVE"
            props.host = ""
            return None
    except Exception as exc:
        result["errors"].append(type(exc).__name__ + ": " + str(exc))
        result["errors"].append(traceback.format_exc())
        with engine._lock:
            engine._state = saved_state
        return None
    return None
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
