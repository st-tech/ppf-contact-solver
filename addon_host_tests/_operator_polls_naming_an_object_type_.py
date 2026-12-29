# File: addon_host_tests/_operator_polls_naming_an_object_type_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A button whose poll names an object type offers that type and no other, and
# the MCP tool doing the same job must take the same types: pass 46 found the
# bending-reference eyedropper greyed for a curve while set_bend_reference
# took a curve rod's reference. Every operator poll under ui/ and mesh_ops/
# that compares an object's type to a literal is listed here with the reason
# its type is right, so a new one is a decision and not an accident, and the
# eyedropper is held to the one set of types the validator compares.
#
#   python -m pytest addon_host_tests/_operator_polls_naming_an_object_type_.py

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADDON = ROOT / "blender_addon"

# "file::Class": reason the type named there is the whole of what the job takes.
ALLOWED = {
    "mesh_ops/fasten_ops.py::OBJECT_OT_TailorFastenSimulate":
        "a simulated trimming is a rigid body, and only a mesh can be one",
    "mesh_ops/turn_edge_ops.py::_TurnOperator":
        "turns selected cut edges of a mesh in Edit Mode",
    "mesh_ops/stitch_ops.py::OBJECT_OT_TailorTopstitch":
        "stitches beside selected mesh edges in Edit Mode",
    "mesh_ops/stitch_ops.py::OBJECT_OT_TailorBarTack":
        "runs between two selected mesh vertices in Edit Mode",
    "mesh_ops/stitch_ops.py::OBJECT_OT_TailorButtonhole":
        "runs between two selected mesh vertices in Edit Mode",
    "mesh_ops/utility_ops.py::OBJECT_OT_SymmetricTriangulate":
        "triangulates mesh faces; no other type has any",
    "ui/dynamics/tailor_panel.py::_MakeMembers":
        "cloth is flat mesh pieces and a figure is a mesh; Add Objects of the group panel takes the rest",
    "ui/dynamics/pin_ops.py::OBJECT_OT_CreatePinVertexGroup":
        "Create pins the edit selection of a mesh, a curve's control points "
        "or a Hair Curves object's points, each by its own branch, as "
        "get_object_vertices(selected=True) and add_pin_vertex_group read them",
    "ui/dynamics/pin_ops.py::OBJECT_OT_PickCenterFromSelected":
        "reads the vertex selection of a mesh in Edit Mode; set_pin_operation "
        "takes the center as a coordinate",
    "ui/dynamics/pin_ops.py::OBJECT_OT_PickVertexCenter":
        "reads the active vertex of a mesh in Edit Mode; set_pin_operation "
        "takes the vertex index",
}


def _polls_naming_a_type() -> set[str]:
    found = set()
    for folder in ("ui", "mesh_ops"):
        for path in sorted((ADDON / folder).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                for fn in node.body:
                    if not (isinstance(fn, ast.FunctionDef) and fn.name == "poll"):
                        continue
                    for sub in ast.walk(fn):
                        if (
                            isinstance(sub, ast.Compare)
                            and isinstance(sub.left, ast.Attribute)
                            and sub.left.attr == "type"
                            and any(
                                isinstance(c, ast.Constant)
                                and c.value in ("MESH", "CURVE", "CURVES")
                                for c in sub.comparators
                            )
                        ):
                            found.add(f"{path.relative_to(ADDON).as_posix()}::{node.name}")
    return found


def test_every_poll_naming_an_object_type_is_listed():
    found = _polls_naming_a_type()
    assert found == set(ALLOWED), (
        "unlisted: %s; stale: %s"
        % (sorted(found - set(ALLOWED)), sorted(set(ALLOWED) - found))
    )


def test_the_bend_reference_eyedropper_offers_what_the_validator_compares():
    text = (ADDON / "core" / "utils.py").read_text(encoding="utf-8")
    start = text.index("def validate_bend_reference")
    body = text[start:text.index("\ndef ", start + 10)]
    # The two source types the validator handles: a curve rod and a mesh.
    assert 'source_obj.type == "CURVE"' in body and 'source_obj.type != "MESH"' in body
    ops = (ADDON / "mesh_ops" / "geometry_ref_ops.py").read_text(encoding="utf-8")
    assert 'BEND_REFERENCE_TYPES = frozenset({"MESH", "CURVE"})' in ops
    assert "obj.type in BEND_REFERENCE_TYPES" in ops
