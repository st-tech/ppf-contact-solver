# File: scenarios/bl_mcp_reload_during_sliced_tool.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The panel's Reload Add-on Now and Full Reload, and disabling the add-on,
# while an MCP call runs a button's operation in slices: the mesh cleaning
# tools, snap_to_vertices, resolve_intersections and add_pin_keyframe. Every
# request goes over HTTP; the scene is the one of bl_mcp_sliced_tools_yield.
#
#   A. the_interrupted_call_is_answered: the client gets an error reply.
#   B. nothing_is_written: meshes, keys and merge pairs are as before, but for
#      the objects a repair had already finished, which its reply says stay.
#   C. the_selection_comes_back: the selected and the active object are the
#      ones the artist had, not the ones the tool selected to work on.
#   D. the_add_on_runs_again: no operation is left running and the server
#      that came back answers a call.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r
from .bl_mcp_sliced_tools_yield import _DRIVER_BODY

NEEDS_BLENDER = True
BACKENDS = ("real",)
# The subject is Blender's event loop, which `--background` has none of.
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_the_interrupted_call_is_answered",
    "B_nothing_is_written",
    "C_the_selection_comes_back",
    "D_the_add_on_runs_again",
)

_BODY = r"""
import sys

CASES = (
    ("scan_meshes", "reload"),
    ("recalculate_normals_outside", "full_reload"),
    ("snap_to_vertices", "disable"),
    ("resolve_intersections", "reload"),
    ("add_pin_keyframe", "full_reload"),
)


def setup_generation():
    # The names and the slowed steps, on the modules the add-on has now.
    exec(SLICED_SOURCE, globals())
    # The reload buttons act from a timer: the run must still be going then.
    globals()["PARTS"] = 40


def chosen():
    layer = bpy.context.view_layer
    active = layer.objects.active
    return (sorted(o.name for o in layer.objects if o.select_get()),
            active.name if active else None)


def choose():
    layer = bpy.context.view_layer
    for obj in layer.objects:
        obj.select_set(obj.name == "Cube2")
    layer.objects.active = bpy.data.objects["Cube2"]


def differs(a, b):
    names = ("location", "vertices", "faces", "curves")
    out = []
    for key in a:
        if a[key] != b[key]:
            out.append([key] + ([n for n, x, y in zip(names, a[key], b[key]) if x != y]
                                if key != "pairs" else []))
    return out


def script():
    globals()["PARTS"] = 40
    build_scene()
    yield
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    ids = [0]
    reload_port = mcp_alloc_free_port()

    def start_reload():
        # The panel's Reload buttons act through the debug server.
        state().reload_port = reload_port
        bpy.ops.addon.start_reload_server()

    def send(name, arguments):
        ids[0] += 1
        body, headers = mcp_build(
            "tools/call", {"name": name, "arguments": arguments}, ids[0])
        box = {}

        def post_it():
            resp = mcp_post(url, body, headers, timeout=40.0)
            box["status"] = resp.get("status")
            box["body"] = resp.get("body")

        thread = threading.Thread(target=post_it, daemon=True)
        thread.start()
        return thread, box

    def wait(thread):
        start = time.monotonic()
        while thread.is_alive():
            if time.monotonic() - start > 45.0:
                raise RuntimeError("the client is still waiting")
            yield

    rows = {}
    for tool, how in CASES:
        load()
        for _ in range(3):
            yield
        choose()
        before, picked = digest(), chosen()
        if how != "disable":
            start_reload()
        parts[0] = 0
        call, box = send(tool, TOOLS[tool]())
        start = time.monotonic()
        while not (stepped.running_label() and parts[0] > 0) and call.is_alive():
            if time.monotonic() - start > 20.0:
                raise RuntimeError("no slice ran for " + tool)
            yield
        running = stepped.running_label()
        old = mcp_mod
        if how == "disable":
            bpy.ops.preferences.addon_disable(module=pkg)
            yield
            bpy.ops.preferences.addon_enable(module=pkg)
            setup_generation()
            port, mcp_mod = mcp_start_server(pkg, port)
        else:
            getattr(bpy.ops.addon, "trigger_" + how)()
        yield from wait(call)
        if how != "disable":
            start = time.monotonic()
            while True:
                new = sys.modules.get(pkg + ".mcp.mcp_server")
                if new is not None and new is not old and new.is_mcp_running():
                    break
                if time.monotonic() - start > 20.0:
                    raise RuntimeError("the MCP server did not come back")
                yield
            mcp_mod = new
            setup_generation()
        for _ in range(5):
            yield
        again, again_box = send("get_scene_info", {})
        yield from wait(again)
        reply = mcp_parse({"body": box.get("body"), "status": box.get("status")})
        rows[tool] = {
            "how": how, "running_at_the_press": running,
            "status": box.get("status"), "reply": str(box.get("body"))[:600],
            "failed": "error" in reply
                      or bool((reply.get("result") or {}).get("isError")),
            "unchanged": digest() == before,
            "differs": differs(before, digest()),
            "picked": picked, "left": chosen(),
            "running": stepped.running_label(),
            "next": mcp_tool_payload(mcp_parse(
                {"body": again_box.get("body"),
                 "status": again_box.get("status")})).get("status"),
        }
        result["phases"].append((time.time(), "%s %s" % (tool, rows[tool])))

    dh.record("A_the_interrupted_call_is_answered",
              all(v["running_at_the_press"] and v["failed"]
                  for v in rows.values()),
              {t: [v["failed"], v["running_at_the_press"], v["reply"][-300:]]
               for t, v in rows.items()})
    # A repair of several objects writes one whole object per step, and says
    # so in its reply: Sheet's winding is repaired before Sheet2 is reached.
    def kept(tool, v):
        return (tool == "recalculate_normals_outside"
                and v["differs"] in ([], [["Sheet", "faces"]])
                and (not v["differs"]) != ("already done stays" in v["reply"]))

    dh.record("B_nothing_is_written",
              all(v["unchanged"] or kept(t, v) for t, v in rows.items()),
              {t: [v["differs"], v["reply"][-420:]] for t, v in rows.items()})
    dh.record("C_the_selection_comes_back",
              all(v["left"] == v["picked"] for v in rows.values()),
              {t: [v["picked"], v["left"]] for t, v in rows.items()})
    dh.record("D_the_add_on_runs_again",
              all(not v["running"] and v["next"] == "success"
                  for v in rows.values()), rows)
    mcp_mod.stop_mcp_server()
    imp(".core.reload_server").stop_reload_server()


_steps = script()


def DEFERRED():
    try:
        next(_steps)
        return 0.01
    except StopIteration:
        return None
    except Exception:
        result["errors"].append(traceback.format_exc())
        return None
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    # The scene, the slowed steps and the calls, without that scenario's script.
    sliced = _DRIVER_BODY[: _DRIVER_BODY.index("def script():")]
    return (dl.DRIVER_LIB + ml.MCP_LIB + "import threading\n" + sliced
            + "SLICED_SOURCE = %r\n" % sliced + _BODY)


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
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
