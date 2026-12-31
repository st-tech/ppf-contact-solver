# File: scenarios/bl_mcp_kept_text_is_english.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A message the add-on keeps is translated on the panel and English over MCP,
# whichever of the two made it.
#
# A tool call runs with translation off, so what a tool writes in that call is
# English. A message made outside a tool call is made in the artist's
# language: a refusal of the panel's Transfer, kept on the connection's error
# line (and logged to the console); how a bake or capture ended, kept for
# get_modal_job_status; why the GPU probe failed, kept for list_solver_gpus. Those
# are read back by status, list and get tools long after, and were answered
# in Japanese. The add-on's translators (``i18n.text``) keep a message's
# template with its text, every tool reply is rendered in English from it,
# and the panel renders it in the language it draws in.
#
# Blender's interface language is Japanese for the whole run. One pinned
# sheet, connected to the rig's server.
#
#   A. panel_refusal_is_translated: the panel's Transfer, refused for a
#      deleted pin group, leaves its refusal in Japanese on the error line.
#   B. kept_messages_are_english_over_mcp: with that refusal kept, a job
#      outcome kept (made as the capture's modal makes it) and a GPU probe
#      failure kept (made as the connection's probe makes it), every read-only
#      tool, and the Run, Resume and Fetch refusals that quote the status, answer
#      with no Japanese, Chinese or Korean in any string.
#   C. kept_messages_keep_their_english: those replies quote the kept
#      messages in English (get_latest_error, get_modal_job_status,
#      list_solver_gpus), so B passed because they were rendered, not
#      dropped.
#   D. repair_row_offered_in_japanese: the panel's Transfer refused for a
#      STATIC collider's stray vertices draws the Remove Isolated Vertices
#      row on a Japanese panel (the row is chosen by the refusal's words).
#   E. mcp_refusal_is_translated_on_the_panel: a refusal made by
#      transfer_data (English) is drawn on the Japanese panel in Japanese.
#   F. repaired_scene_transfers: with the scene repaired, transfer_data is
#      accepted, so the refusals came from the scene and not the language.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True

# headless-ok: no window, no GL, no popups; the panel is drawn into a
# recording layout and the stages run inside the call.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import re
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "kept_text_is_english"
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")

# Tools a sweep must not call: they end the connection or the add-on, which
# the rest of the run needs.
SKIP = {"disconnect", "reload_addon", "stop_mcp_server"}


class _FakeLayout:
    # Records label() and operator() so the panel can be read without a
    # real UILayout.
    def __init__(self):
        self.operators = []
        self.labels = []
        self.enabled = True
        self.alert = False

    def prop(self, *a, **kw):
        pass

    def prop_enum(self, *a, **kw):
        pass

    def label(self, text="", icon="", **kw):
        self.labels.append(str(text))

    def operator(self, idname, *a, **kw):
        self.operators.append(idname)
        return self

    def separator(self, *a, **kw):
        pass

    def row(self, **kw):
        return self

    def column(self, **kw):
        return self

    def box(self):
        return self

    def split(self, **kw):
        return self


class _PanelSelf:
    def __init__(self, layout):
        self.layout = layout


class _Op:
    # What report_outcome reports on: the modal operator it ends.
    def report(self, level, message):
        pass


def non_english(value, path=""):
    found = []
    if isinstance(value, str):
        if CJK.search(value):
            found.append("%s: %s" % (path, value[:160]))
    elif isinstance(value, dict):
        for k, v in value.items():
            found += non_english(v, path + "." + str(k))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            found += non_english(v, path + "[%d]" % i)
    return found


try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    main_panel = __import__(pkg + ".ui.main_panel", fromlist=["MAIN_PT_RemotePanel"])
    job_outcomes = __import__(pkg + ".ui.dynamics.job_outcomes",
                              fromlist=["report_outcome"])
    capture_ops = __import__(pkg + ".ui.dynamics.static_deform_ops",
                             fromlist=["iface_"])
    gpu_devices = __import__(pkg + ".core.gpu_devices",
                             fromlist=["record_probe_failure"])
    effect_runner = __import__(pkg + ".core.effect_runner", fromlist=["iface_"])

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def wait(predicate, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if predicate():
                return True
            time.sleep(0.05)
        return False

    def settled():
        wait(lambda: not dh.com.busy(), 120.0)
        dh.settle_idle(timeout=20.0)

    def press_transfer():
        # The panel's button, its stages run in this call. The refusal is
        # left on the error line.
        dh.com.set_error("")
        settled()
        try:
            bpy.ops.solver.transfer("EXEC_DEFAULT", at_once=True)
        except RuntimeError:
            pass
        settled()
        return dh.com.error

    def draw_panel():
        fl = _FakeLayout()
        main_panel.MAIN_PT_RemotePanel.draw(_PanelSelf(fl), bpy.context)
        return fl

    view = bpy.context.preferences.view
    view.language = "ja_JP"
    view.use_translate_interface = True
    view.use_translate_tooltips = True
    view.use_translate_reports = True

    plane = dh.reset_scene_to_pinned_plane(name="Sheet")
    root = dh.configure_state(project_name=PROJECT, frame_count=4)
    root.state.show_connection = True
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
    wait(lambda: dh.facade.engine.state.server.name != "UNKNOWN", 30.0)
    settled()

    # ----- A: a refusal of the panel's Transfer, kept -----------------------
    plane.vertex_groups.remove(plane.vertex_groups["AllPin"])
    kept_error = press_transfer()
    dh.record("A_panel_refusal_is_translated",
              bool(CJK.search(kept_error)) and "AllPin" in kept_error,
              {"error": kept_error[:400]})

    # A job outcome made as the capture's modal makes it (outside any tool
    # call), and a GPU probe failure made as the connection's probe makes it.
    job_outcomes.report_outcome(
        _Op(), job_outcomes.STATIC_CAPTURE, "INFO",
        capture_ops.iface_("Capture aborted"))
    gpu_devices.record_probe_failure(
        effect_runner.iface_(
            "nvidia-smi failed on the solver host: {detail}"
        ).format(detail="exit 127"))
    kept_outcome = job_outcomes.last_outcomes[job_outcomes.STATIC_CAPTURE]["message"]
    kept_probe = gpu_devices.gpu_probe_error()

    # ----- B: every read-only tool, and the refusals quoting the status -----
    names = sorted(
        n for n, e in registry.items()
        if e["schema"].get("annotations", {}).get("readOnlyHint")
        and n not in SKIP
    )
    names += ["run_simulation", "resume_simulation", "fetch_animation"]
    leaks = {}
    replies = {}
    for name in names:
        try:
            reply = tool(name)
        except Exception as exc:
            reply = {"raised": "%s: %s" % (type(exc).__name__, exc)}
        replies[name] = reply
        bad = non_english(reply)
        if bad:
            leaks[name] = bad[:4]
    dh.record("B_kept_messages_are_english_over_mcp",
              not leaks and len(names) > 20,
              {"leaks": leaks, "tools": len(names),
               "kept": [kept_error[:200], kept_outcome, kept_probe]})

    latest = replies.get("get_latest_error", {}).get("local_error") or ""
    outcome = (replies.get("get_modal_job_status", {}).get("last_outcomes") or {}).get(
        job_outcomes.STATIC_CAPTURE, {}).get("message", "")
    probe = replies.get("list_solver_gpus", {}).get("probe_error") or ""
    dh.record("C_kept_messages_keep_their_english",
              "Pin 'AllPin'" in latest
              and "its vertex group no longer exists" in latest
              and outcome == "Capture aborted"
              and probe == "nvidia-smi failed on the solver host: exit 127",
              {"latest": latest[:300], "outcome": outcome, "probe": probe})
    plane.vertex_groups.new(name="AllPin").add([0, 1, 2, 3], 1.0, "REPLACE")
    gpu_devices.forget_devices()

    # ----- D: the repair row on a Japanese panel ----------------------------
    mesh = bpy.data.meshes.new("Stray")
    mesh.from_pydata(
        [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
         (3, 3, 3), (4, 4, 4), (5, 5, 5)],
        [], [(0, 1, 2, 3)])
    mesh.update()
    stray = bpy.data.objects.new("Stray", mesh)
    bpy.context.scene.collection.objects.link(stray)
    collider = dh.api.solver.create_group("Collider", "STATIC")
    collider.add(stray.name)
    iso_error = press_transfer()
    panel = draw_panel()
    dh.record("D_repair_row_offered_in_japanese",
              bool(CJK.search(iso_error))
              and "ssh.remove_isolated_vertices" in panel.operators,
              {"error": iso_error[:300], "operators": panel.operators[-12:]})

    # ----- E: a refusal made over MCP, drawn on the Japanese panel ----------
    dh.com.set_error("")
    settled()
    reply_e = tool("transfer_data")
    settled()
    made = dh.com.error
    panel = draw_panel()
    drawn = [t for t in panel.labels if "Stray" in t]
    dh.record("E_mcp_refusal_is_translated_on_the_panel",
              reply_e.get("status") == "error"
              and not CJK.search(reply_e.get("message", ""))
              and "isolated" in reply_e.get("message", "")
              and bool(drawn) and all(CJK.search(t) for t in drawn),
              {"reply": reply_e, "drawn": drawn[:4], "kept": made[:300]})
    dh.com.set_error("")
    settled()

    # ----- F: the repaired scene --------------------------------------------
    collider.delete()
    bpy.data.objects.remove(stray)
    reply_f = tool("transfer_data")
    built = reply_f.get("status") == "success" and wait(
        lambda: not dh.com.busy()
        and dh.facade.engine.state.solver.name == "READY", 120.0)
    settled()
    dh.record("F_repaired_scene_transfers", built,
              {"reply": reply_f, "error": dh.com.error[:300]})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
finally:
    view = bpy.context.preferences.view
    view.language = "en_US"
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 600.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
