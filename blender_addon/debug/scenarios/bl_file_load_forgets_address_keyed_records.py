# File: scenarios/bl_file_load_forgets_address_keyed_records.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Records the add-on keeps by the ADDRESS of a Blender struct are dropped when
# a file is loaded: the load frees the structs and hands their addresses out
# again, so a record kept across it would be found by an owner of the file just
# opened that happens to sit where the old one did.
#
#   A. refusal_dropped_on_open: the refusal a dropdown drew under a profile row
#      (and the entry name Reload would try again) is gone after opening a copy
#      of the file, although the copy stores the same profile path.
#   B. boundary_memo_dropped_on_open: the Hair Curves cache-boundary memo (keyed
#      by object address) is empty after the open.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: nothing here waits for the event loop; the load handlers run
# inside the open call.

BACKENDS = ("real",)

_DRIVER_TEMPLATE = r"""
import bpy, os, shutil, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(m):
    return __import__(pkg + m, fromlist=["x"])


try:
    groups = imp(".models.groups")
    ps = imp(".ui.profile_selection")
    hc = imp(".core.hair_curves")
    work = tempfile.mkdtemp(prefix="ppf_addr_keyed_")
    profile = os.path.join(work, "scene_profile.toml")
    with open(profile, "w", encoding="utf-8") as f:
        f.write('["Present"]\n')
    state = groups.get_addon_data(bpy.context.scene).state
    state.scene_profile_path = profile
    prop = "scene_profile_selection"
    accepted = ps.gate(prop)(state, "Ghost")
    held = ps.row_refusal(state, prop)
    hc._boundary_memo[state.as_pointer()] = (("stack",), 0)

    first = os.path.join(work, "a.blend")
    bpy.ops.wm.save_as_mainfile(filepath=first)
    second = os.path.join(work, "b.blend")
    shutil.copyfile(first, second)
    bpy.ops.wm.open_mainfile(filepath=second)

    state = groups.get_addon_data(bpy.context.scene).state
    result["checks"]["A_refusal_dropped_on_open"] = {
        "ok": accepted is False and held is not None
        and state.scene_profile_path == profile
        and ps.row_refusal(state, prop) is None
        and not ps._refused and not ps._accepted,
        "details": {"gate": accepted, "before": held,
                    "after": ps.row_refusal(state, prop),
                    "path_kept": state.scene_profile_path == profile,
                    "records": [len(ps._refused), len(ps._accepted)]},
    }
    result["checks"]["B_boundary_memo_dropped_on_open"] = {
        "ok": not hc._boundary_memo,
        "details": {"memo": len(hc._boundary_memo)},
    }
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
