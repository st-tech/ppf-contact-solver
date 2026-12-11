# File: scenarios/bl_encode_refusal_language.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A scene the encode refuses is refused in the artist's language on the
# panel, and in English over MCP.
#
# The rest of the add-on's messages go through the catalogs; the encoder's
# refusals were f-strings, so a Japanese panel showed them in English. They
# are catalog templates now, filled in where they are written, and a tool
# call runs with translation off, so the same template answers MCP in
# English.
#
# Blender's interface language is Japanese for the whole run. One pinned
# sheet, connected to the rig's server; the Transfer button is pressed the
# way the panel presses it (its stages run in one call) and transfer_data is
# called the way an MCP client calls it.
#
#   A. geometry_refusal_is_translated_on_the_panel: with the pin's vertex
#      group deleted, Transfer is refused with the Japanese sentence, which
#      is what the panel's error line shows (``com.error``), naming the pin.
#   B. geometry_refusal_is_english_over_mcp: transfer_data is refused with
#      the English sentence and no Japanese in it.
#   C. parameter_refusal_is_translated_on_the_panel: a wind strength with a
#      zero direction (the panel stores it while the artist types) is
#      refused in Japanese, the wind named by the catalog's own word for it.
#   D. parameter_refusal_is_english_over_mcp: the same scene over MCP is
#      refused in English.
#   E. repaired_scene_transfers: with both repaired, transfer_data is
#      accepted, so the refusals came from the scene and not the language.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True

# headless-ok: no window, no GL, no popups; the stages run inside the call.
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
PROJECT = "encode_refusal_language"
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()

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
        # The panel's button, its stages run in this call; what the panel's
        # error line then shows is com.error.
        dh.com.set_error("")
        try:
            bpy.ops.solver.transfer("EXEC_DEFAULT", at_once=True)
            raised = ""
        except RuntimeError as exc:
            raised = str(exc)
        # The error line is set through the engine, so it reads back once
        # the ticks that follow the press have run.
        settled()
        shown = dh.com.error
        clear()
        return raised, shown

    def clear():
        dh.com.set_error("")
        settled()

    def mcp_transfer():
        answer = tool("transfer_data")
        settled()
        clear()
        return answer

    view = bpy.context.preferences.view
    view.language = "ja_JP"
    view.use_translate_interface = True
    view.use_translate_tooltips = True
    view.use_translate_reports = True

    plane = dh.reset_scene_to_pinned_plane(name="Sheet")
    root = dh.configure_state(project_name=PROJECT, frame_count=4)
    state = root.state
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
    # The first status answers after a connect settle before a press, so
    # none of them lands on the error line the press writes.
    wait(lambda: dh.facade.engine.state.server.name != "UNKNOWN", 30.0)
    settled()

    # ----- A, B: a geometry refusal ------------------------------------------
    plane.vertex_groups.remove(plane.vertex_groups["AllPin"])
    raised_a, shown_a = press_transfer()
    reply_b = mcp_transfer()
    text_b = reply_b.get("message", "")
    dh.record("A_geometry_refusal_is_translated_on_the_panel",
              "AllPin" in shown_a and "ピン" in shown_a
              and "頂点グループがもう存在しません" in shown_a
              and "no longer exists" not in shown_a,
              {"raised": raised_a[:400], "shown": shown_a[:400]})
    dh.record("B_geometry_refusal_is_english_over_mcp",
              reply_b.get("status") == "error"
              and "Pin 'AllPin'" in text_b
              and "its vertex group no longer exists" in text_b
              and not CJK.search(text_b),
              {"reply": reply_b})
    plane.vertex_groups.new(name="AllPin").add([0, 1, 2, 3], 1.0, "REPLACE")

    # ----- C, D: a parameter refusal -----------------------------------------
    state.wind_direction = (0.0, 0.0, 0.0)
    state.wind_strength = 3.0
    raised_c, shown_c = press_transfer()
    reply_d = mcp_transfer()
    text_d = reply_d.get("message", "")
    dh.record("C_parameter_refusal_is_translated_on_the_panel",
              "風" in shown_c and "方向の長さがゼロ" in shown_c
              and "zero-length" not in shown_c,
              {"raised": raised_c[:400], "shown": shown_c[:400]})
    dh.record("D_parameter_refusal_is_english_over_mcp",
              reply_d.get("status") == "error"
              and "Wind has a zero-length direction" in text_d
              and not CJK.search(text_d),
              {"reply": reply_d})
    state.wind_direction = (1.0, 0.0, 0.0)
    state.wind_strength = 0.0

    # ----- E: the repaired scene ---------------------------------------------
    reply_e = tool("transfer_data")
    built = reply_e.get("status") == "success" and wait(
        lambda: not dh.com.busy()
        and dh.facade.engine.state.solver.name == "READY", 120.0)
    settled()
    dh.record("E_repaired_scene_transfers", built, {"reply": reply_e})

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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
