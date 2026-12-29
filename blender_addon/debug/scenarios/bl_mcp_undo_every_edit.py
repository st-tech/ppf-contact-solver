# File: scenarios/bl_mcp_undo_every_edit.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# One Ctrl+Z takes back exactly what an accepted write tool wrote, and one
# Ctrl+Shift+Z puts it back.
#
# bl_mcp_undo holds the step classes for a handful of tools; this runs the
# accepted-effects cases (about a hundred write tools over every group type,
# _accept_cases.py) through the executor's recorder on a fixture whose state
# was pushed as a step first. For each:
#
#   undo_<case>  -- after one undo, the full snapshot of the fixture (add-on
#                   state of every scene, object data, animation, datablock
#                   names, files, selection) equals the one taken before the
#                   call;
#   redo_<case>  -- after one redo it equals the one taken after the call.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _accept_cases as ac
from . import _fuzz_lib as fl
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)
ON_DEMAND = True

PLATFORMS = ("linux", "win32")

# The undo history, which a background Blender does not keep.
NEEDS_EVENT_LOOP = True


# Write tools the accepted-effects cases do not call, with valid arguments on
# the fuzzer's fixture; only their undo, redo and saved file are judged here.
_EXTRA_CASES = r'''
def _extra(tool, args, prep=None, undo_allow=()):
    ACCEPT_CASES.append(dict(tool=tool, args=args, check=lambda m: True, allow=[], prep=prep,
                             before=lambda: None, label="extra_" + tool, undo_allow=undo_allow))

_extra("add_pin_keyframe", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinB"})
_extra("refresh_full_pin_state", lambda: {"group_uuid": CTX["solid"], "vertex_group_identifier": "Solid::sp"})
_extra("set_bend_reference", lambda: {"group_uuid": CTX["shell"], "object_name": "Cloth", "reference_object_name": "Cloth2"},
       lambda: T("set_group_material_properties", group_uuid=CTX["shell"], properties={"bend_rest_angle_source": "FROM_REFERENCE"}))
_extra("merge_by_distance", lambda: {"object_names": ["Cloth"], "acknowledge": True})
_extra("remove_loose_vertices", lambda: {"object_names": ["Cloth"], "acknowledge": True})
_extra("dissolve_degenerate_faces", lambda: {"object_names": ["Cloth"], "acknowledge": True})
_extra("delete_duplicate_faces", lambda: {"object_names": ["Cloth"]})
_extra("triangulate_for_solver", lambda: {"object_names": ["Cloth"]})
_extra("recalculate_normals_outside", lambda: {"object_names": ["Cloth"]})
_extra("symmetric_triangulate", lambda: {"object_names": ["Cloth"]})
_extra("paste_pin_operations", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA"})
_extra("clear_pin_deformation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD"},
       lambda: (T("add_pin_vertex_group", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD"),
                T("set_pin_animation", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD",
                  positions=[[[0.0, 0.0, 1.0]] * 25] * 3)),
       # The capture's file is deleted for good; the undo takes back the flag
       # and the embedded move that named it.
       undo_allow=("__pindeform.pc2", "/has_captured_anim", "/operations"))
_extra("set_rest_shape_source", lambda: {"group_uuid": CTX["shell"], "object_name": "Cloth", "source": "INITIAL"})
_extra("set_grain_angle", lambda: {"group_uuid": CTX["shell"], "object_name": "Cloth", "angle": 0.0})
_extra("run_uuid_migration", lambda: {})
_extra("clear_profile_path", lambda: {"kind": "SCENE"})
_extra("set_force_field_targets", lambda: {"source": "SCRIPT"})
'''


def _build_driver(ctx: r.ScenarioContext) -> str:
    cfg = (
        "import tempfile\n"
        'FUZZ_CFG = {"tools": None, "out": None, "trim": True, "undo": True,\n'
        '            "dir": tempfile.mkdtemp(prefix="ppf_undo_")}\n'
    )
    return cfg + ac.ACCEPT_CASES_SRC + _EXTRA_CASES + fl.FUZZ_LIB


# This sweep is registered as 6 scenarios (this one and ``bl_mcp_undo_every_edit_part2`` to
# ``_part6``). Each runs every 6-th case of the sweep from its own position
# (``_fuzz_lib.shard``), so together they run every case once, each with the
# checks of the whole.
SHARD = (0, 6)


def build_driver(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> str:
    return fl.with_shard(_build_driver(ctx), shard)


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 900.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
