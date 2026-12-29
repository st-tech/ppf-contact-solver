# File: scenarios/bl_fetch_asks_for_frames_once.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Fetch All works out the frames it still has to download without searching
# the list of fetched ones once per frame.
#
# Asked of the list, a run of 16000 frames already on the objects cost half a
# second of comparisons on the I/O worker, four times that at twice the frames.
# The count of searches is asserted, not a time.
#
# Subtests:
#   A. missing_frames_are_queued: the frames not fetched, in order.
#   B. the_list_is_not_searched: no membership test reaches the list.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# The download is stubbed: nothing talks to a solver.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import numpy

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

facade = __import__(pkg + ".core.facade", fromlist=["_"])
dh = DriverHelpers(pkg, result)
runner = facade.runner
FRAMES = 40
# Every frame but these is fetched already.
MISSING = [7, 23, 40]
asked = []


class Searched(list):
    def __contains__(self, value):
        asked.append(value)
        return super().__contains__(value)


class Stub:
    backend_type = "linux_native"
    current_directory = "/nowhere"

    def receive_data(self, path, project, chunk_size=None, **_):
        return numpy.zeros(3, dtype=numpy.float32).tobytes()


runner._backend = Stub()
runner._project_name = "asks_once"
runner._count_remote_frames = lambda root: FRAMES
runner._drop_stale_session_artifacts = lambda epoch: epoch
runner._ensure_anim_map = lambda root: None
runner._anim_statistics_manifest = b""
runner._ensure_fluid_scene = lambda *_: b""
runner._anim_display_pin_map = None
runner._anim_frames.clear()
fetched = runner._fetched = Searched(
    n for n in range(1, FRAMES + 1) if n not in MISSING)
runner._do_fetch_frames("/nowhere", FRAMES, fetched, False, fetch_id=1,
                        epoch=runner.animation_epoch)
queued = [frame[0] for frame in runner._anim_frames]
dh.record("A_missing_frames_are_queued", queued == MISSING,
          {"queued": queued, "fetched": len(fetched)})
dh.record("B_the_list_is_not_searched", not asked,
          {"searches": len(asked)})
runner._anim_frames.clear()
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
