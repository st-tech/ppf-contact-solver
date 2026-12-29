# File: _python_api_reference_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The documentation build generates the Blender Python API reference from the
# sources and stops on a method it cannot document, such as one with parameters
# and no ``Args:`` block. Nothing else runs that generator before a change
# lands, so its checks run here. The generator's own main() is run, with only
# the reST rendering (the one part that needs Sphinx) and the output file
# replaced, so what passes here is what the build accepts.
#
#   python -m pytest addon_host_tests/_python_api_reference_.py

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "docs" / "generate_blender_api_reference.py"


class _Sink:
    """Stands in for the output file, so that nothing is written."""

    parent = types.SimpleNamespace(mkdir=lambda **_: None)

    def write_text(self, _text: str) -> None:
        pass

    def relative_to(self, _root) -> str:
        return "nothing"


def _generator(monkeypatch):
    napoleon = types.ModuleType("sphinx.ext.napoleon")
    napoleon.GoogleDocstring = lambda doc: doc
    for name in ("sphinx", "sphinx.ext"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "sphinx.ext.napoleon", napoleon)
    spec = importlib.util.spec_from_file_location("_api_reference_generator", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUTPUT_FILE = _Sink()
    return module


def _refusal(module, capsys) -> str:
    """Why the generator stops, or "" when it would write the reference."""
    try:
        module.main()
    except SystemExit:
        return capsys.readouterr().err.strip()
    return ""


def test_the_reference_of_the_tree_can_be_generated(monkeypatch, capsys):
    why = _refusal(_generator(monkeypatch), capsys)
    if why:
        pytest.fail(f"docs/build.sh would fail: {why}", pytrace=False)


@pytest.mark.parametrize("body, said", [
    ('    def grab(self, name):\n        """Grab it."""\n', "has parameters but no 'Args:' block"),
    ('    def grab(self, *, name=None):\n        """Grab it."""\n', "has parameters but no 'Args:' block"),
    ('    def grab(self):\n        pass\n', "has no docstring"),
])
def test_a_method_the_build_refuses_is_named(monkeypatch, capsys, tmp_path, body, said):
    package = tmp_path / "api"
    package.mkdir()
    (package / "solver.py").write_text(
        '@blender_api\nclass _Solver:\n    """The solver."""\n\n    @blender_api\n' + body)
    module = _generator(monkeypatch)
    module.REPO_ROOT, module.API_PACKAGE = tmp_path, package
    why = _refusal(module, capsys)
    assert "Solver.grab" in why
    assert said in why
