# File: addon_host_tests/_feature_markers_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every Blender UI panel and operator, every Blender Python API member and every
# frontend API name carries a `# [feature] <id>` comment in the code, and the
# docs carry the same id in a `<!-- [feature] <id> -->` comment where the
# feature is described (docs/tools/feature_markers.py explains the format). The
# real tree must pair up, and each kind of gap must be reported: the cases
# below build a small tree, break it one way at a time and expect that gap.
#
#   python -m pytest addon_host_tests/_feature_markers_.py

from __future__ import annotations

import importlib.util
import sys
import textwrap
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "blender_addon" / "debug" / "feature_markers.py"


def _load():
    spec = importlib.util.spec_from_file_location("feature_markers", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_every_feature_is_marked_in_the_code_and_the_docs():
    problems = _load().check()
    assert not problems, "\n".join(problems[:60]) + (
        f"\n... {len(problems)} gaps; run python3 docs/tools/feature_markers.py check")


def test_every_panel_has_a_screenshot_target_and_every_target_a_panel():
    """Capturing: ``docs/tools/screenshots.py`` shoots a panel by its id."""
    import tomllib
    module = _load()
    shots = []
    for path in sorted((module.DOCS / "tools" / "shots").glob("*.toml")):
        shots += tomllib.loads(path.read_text(encoding="utf-8")).get("shot", [])
    shot_panels = {s["panel"] for s in shots} - {"WINDOW"}
    features, _ = module.inventory()
    panels = {f.id.split(":", 1)[1] for f in features if f.id.startswith("panel:")}
    assert panels - shot_panels == set(), "panels with no screenshot target"
    assert shot_panels - panels == set(), "screenshot targets that are not panels"


ADDON_SOURCE = '''
# [feature] panel:MAIN_PT_Demo
class MAIN_PT_Demo(bpy.types.Panel):
    bl_idname = "MAIN_PT_Demo"
    bl_label = "Demo"


# [feature] op:ppf.demo
class DEMO_OT_run(bpy.types.Operator):
    bl_idname = "ppf.demo"
    bl_label = "Run Demo"


# [feature] api:_Thing
@blender_api
class _Thing:
    # [feature] api:_Thing.go
    @blender_api
    def go(self):
        pass
'''
FRONTEND_INIT = '__all__ = ["Widget", "tool"]\n'
FRONTEND_SOURCE = '''
# [feature] frontend:Widget
class Widget:
    """A widget."""

    # [feature] frontend:Widget.spin
    def spin(self):
        """Spin it."""


# [feature] frontend:tool
def tool():
    """A tool."""
'''
DOC_SOURCE = """\
# Demo

The **Demo** panel. <!-- [feature] panel:MAIN_PT_Demo -->

| **Run Demo** | runs it | <!-- [feature] op:ppf.demo -->

<!-- [feature] api:_Thing -->
<!-- [feature] api:_Thing.go -->
"""


@pytest.fixture
def tree(tmp_path, monkeypatch):
    module = _load()
    (tmp_path / "blender_addon").mkdir()
    (tmp_path / "frontend").mkdir()
    (tmp_path / "docs" / "blender_addon").mkdir(parents=True)
    (tmp_path / "blender_addon" / "demo.py").write_text(textwrap.dedent(ADDON_SOURCE))
    (tmp_path / "frontend" / "__init__.py").write_text(FRONTEND_INIT)
    (tmp_path / "frontend" / "_widget_.py").write_text(textwrap.dedent(FRONTEND_SOURCE))
    (tmp_path / "docs" / "blender_addon" / "demo.md").write_text(DOC_SOURCE)
    for name, value in {"ROOT": tmp_path, "ADDON": tmp_path / "blender_addon",
                        "FRONTEND": tmp_path / "frontend",
                        "DOCS": tmp_path / "docs", "DOC_PAGES": tmp_path / "docs" / "blender_addon"}.items():
        monkeypatch.setattr(module, name, value)
    module.tree_root = tmp_path
    return module


def _edit(root: Path, relative: str, old: str, new: str) -> None:
    path = root / relative
    text = path.read_text()
    assert old in text, old
    path.write_text(text.replace(old, new, 1))


def test_a_paired_tree_is_clean(tree):
    assert tree.check() == []


def test_a_feature_without_a_code_marker_is_reported(tree):
    _edit(tree.tree_root, "blender_addon/demo.py", "# [feature] op:ppf.demo\n", "")
    assert any(p.startswith("no code marker: op:ppf.demo") for p in tree.check())


def test_a_code_marker_without_a_feature_is_reported(tree):
    _edit(tree.tree_root, "blender_addon/demo.py", "# [feature] op:ppf.demo",
          "# [feature] op:ppf.demo\n# [feature] op:ppf.gone")
    assert any(p.startswith("code marker without a feature: op:ppf.gone") for p in tree.check())


def test_a_feature_without_a_doc_marker_is_reported(tree):
    _edit(tree.tree_root, "docs/blender_addon/demo.md", " <!-- [feature] op:ppf.demo -->", "")
    assert "no doc marker: op:ppf.demo" in tree.check()


def test_a_doc_marker_without_a_feature_is_reported(tree):
    _edit(tree.tree_root, "docs/blender_addon/demo.md", "# Demo", "# Demo\n<!-- [feature] op:ppf.gone -->")
    assert any(p.startswith("doc marker without a feature: op:ppf.gone") for p in tree.check())


def test_a_duplicate_feature_id_is_reported(tree):
    path = tree.tree_root / "blender_addon" / "demo.py"
    path.write_text(path.read_text() + (
        '\n\n# [feature] op:ppf.demo\nclass OTHER_OT_run(bpy.types.Operator):\n'
        '    bl_idname = "ppf.demo"\n    bl_label = "Other"\n'))
    assert any(p.startswith("duplicate feature id") for p in tree.check())


def test_a_frontend_name_with_a_docstring_needs_no_doc_marker(tree):
    assert not any("frontend:" in p for p in tree.check())


def test_a_frontend_name_without_a_docstring_needs_a_doc_marker(tree):
    _edit(tree.tree_root, "frontend/_widget_.py", '        """Spin it."""\n', "        pass\n")
    assert "no doc marker: frontend:Widget.spin" in tree.check()


def test_a_marker_not_directly_above_its_feature_is_reported(tree):
    _edit(tree.tree_root, "blender_addon/demo.py", "# [feature] op:ppf.demo\n", "# [feature] op:ppf.demo\n\n")
    assert any(p.startswith("no code marker: op:ppf.demo") for p in tree.check())


def test_add_code_marks_a_new_feature(tree):
    _edit(tree.tree_root, "blender_addon/demo.py", "# [feature] op:ppf.demo\n", "")
    assert tree.add_code() == 1
    assert not any(p.startswith("no code marker") for p in tree.check())
