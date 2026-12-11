# File: scenarios/bl_frame_range_past_timeline.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A solve whose last frame lies past the timeline's last is refused at
# Transfer, as set_scene_parameters refuses leaving one.
#
# Starting Frame and Frame Count each stop at the timeline's last frame, but
# their sum can pass it. set_scene_parameters refused such a range while the
# panel took it and Transfer encoded it, so the solve ran on frames the
# timeline does not show. The encode now refuses it with the sentence the
# tool uses.
#
# Subtests:
#   A. panel_range_past_the_timeline_is_refused: Starting Frame at the
#      timeline's last frame with 180 frames, set on the fields as the panel
#      does, is refused at encode naming the last frame; the same through
#      the scene's start frame (Take Start from Scene) too.
#   B. the_tool_refuses_the_same_range: set_scene_parameters refuses it
#      with the same sentence and writes nothing.
#   C. a_range_ending_on_the_last_frame_encodes: 180 frames ending exactly on
#      the timeline's last frame encode, and the tool takes that range.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# headless-ok: encodes only; no window, GL or popup.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    reg = __import__(pkg + ".mcp.decorators", fromlist=["x"]).get_handler_registry()
    limits = __import__(pkg + ".core.limits", fromlist=["MAX_TIMELINE_FRAME"])
    last = int(limits.MAX_TIMELINE_FRAME)

    plane = dh.reset_scene_to_pinned_plane(name="RangeSheet")
    root = dh.configure_state(project_name="frame_range_past_timeline", frame_count=10)
    state = root.state
    group = dh.api.solver.create_group("Cloth", "SHELL")
    group.add(plane.name)
    group.create_pin(plane.name, "AllPin")

    def encode():
        try:
            dh.encode_payload()
            return ""
        except ValueError as exc:
            return str(exc)

    # ---- A: the panel's fields --------------------------------------------
    state.use_scene_frame_start = False
    state.frame_count = 180
    state.frame_start = last
    field = encode()
    state.frame_start = 1
    state.use_scene_frame_start = True
    bpy.context.scene.frame_start = last
    scene_start = encode()
    bpy.context.scene.frame_start = 1
    state.use_scene_frame_start = False
    needle = "would end on frame %d" % (last + 179)
    dh.record("A_panel_range_past_the_timeline_is_refused",
              needle in field and needle in scene_start,
              {"field": field, "scene_start": scene_start})

    # ---- B: the tool ------------------------------------------------------
    before = (state.frame_start, state.frame_count)
    reply = reg["set_scene_parameters"]["func"]({"frame_start": last})
    dh.record("B_the_tool_refuses_the_same_range",
              reply.get("status") == "error" and needle in reply.get("message", "")
              and field.split(";")[0] in reply.get("message", "")
              and (state.frame_start, state.frame_count) == before,
              {"reply": reply, "after": (state.frame_start, state.frame_count)})

    # ---- C: a range ending on the last frame ------------------------------
    state.frame_start = last - 179
    fits = encode()
    taken = reg["set_scene_parameters"]["func"]({"frame_start": last - 179})
    dh.record("C_a_range_ending_on_the_last_frame_encodes",
              fits == "" and taken.get("status") == "success",
              {"encode": fits, "tool": taken})

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(dict(result.get("checks", {})))
