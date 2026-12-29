# File: addon_host_tests/_setters_refuse_an_empty_call_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A setter whose arguments are all optional refuses a call that names nothing
# to change. set_scene_parameters, set_force_field_settings, set_pin_settings,
# set_object_locks, set_object_tet_settings and set_collider_properties used
# to answer such a call with success ("Updated 0 ..."), where their siblings
# refused it, so a client could not tell a change that happened from one that
# did not.
#
# The check reads each ``set_*`` handler under mcp/handlers: one with two or
# more optional (default None) arguments has to carry a refusal for the empty
# call in its own code, not its docstring, or be listed below with the reason
# it has none. A new setter that does neither fails here.
#
#   python -m pytest addon_host_tests/_setters_refuse_an_empty_call_.py

from __future__ import annotations

import ast
import re
from pathlib import Path

HANDLERS = Path(__file__).resolve().parents[1] / "blender_addon" / "mcp" / "handlers"

REFUSAL = re.compile(
    r"Nothing to set|[Nn]o field|cannot be empty|no field to change")

# setter -> why an empty call is not a refusal
EXEMPT = {
    "set_solver_gpu": "no argument is the documented way to clear the "
                      "selection to automatic",
    "set_scene_keyframe": "the optional value and vector are alternatives "
                          "the handler requires one of by the setting's kind",
    "set_group_material_keyframe": "the group, slider, frame and value are "
                                   "required; the optional interpolation and "
                                   "easing only shape the key",
    "set_rest_shape_source": "the source is required; the UV map and scale of "
                             "a flat pattern only go with it",
}


def _setters():
    for path in sorted(HANDLERS.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        for node in ast.parse(source).body:
            if not (isinstance(node, ast.FunctionDef)
                    and node.name.startswith("set_")):
                continue
            args = node.args
            defaults = args.defaults
            named = args.args[len(args.args) - len(defaults):]
            optional = [
                a.arg for a, d in zip(named, defaults)
                if isinstance(d, ast.Constant) and d.value is None
            ]
            doc = ast.get_docstring(node, clean=False) or ""
            code = (ast.get_source_segment(source, node) or "").replace(doc, "")
            yield node.name, optional, code


def test_every_optional_setter_refuses_an_empty_call():
    missing = [
        name for name, optional, code in _setters()
        if len(optional) >= 2 and name not in EXEMPT
        and not REFUSAL.search(code)
    ]
    assert not missing, missing


def test_the_exemptions_are_current():
    seen = {name: optional for name, optional, _ in _setters()}
    stale = [
        name for name in EXEMPT
        if name not in seen or len(seen[name]) < 2
    ]
    assert not stale, stale
