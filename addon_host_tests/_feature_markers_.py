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
import re
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "blender_addon" / "debug" / "feature_markers.py"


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
    shot_panels = {p for s in shots for p in (s["panel"], *s.get("shows", ()))} - {"WINDOW"}
    features, _ = module.inventory()
    panels = {f.id.split(":", 1)[1] for f in features if f.id.startswith("panel:")}
    assert panels - shot_panels == set(), "panels with no screenshot target"
    assert shot_panels - panels == set(), "screenshot targets that are not panels"


ADDON_SOURCE = '''
# [feature] panel:MAIN_PT_Demo
class MAIN_PT_Demo(bpy.types.Panel):
    bl_idname = "MAIN_PT_Demo"
    bl_label = "Demo"

    def draw(self, context):
        layout = self.layout
        layout.label(text="Demo Options")
        # [feature] hint:MAIN_PT_Demo.nothing_runs_until_you_press_run
        layout.label(text="Nothing runs until you press Run Demo.")


# [feature] op:ppf.demo
class DEMO_OT_run(bpy.types.Operator):
    bl_idname = "ppf.demo"
    bl_label = "Run Demo"

    def execute(self, context):
        if not context.selected_objects:
            # [feature] msg:DEMO_OT_run.select_an_object_first_to_run
            self.report({"ERROR"}, iface_("Select an object first to run the demo."))
            return {"CANCELLED"}
        self.report({"ERROR"}, str(context))  # a dynamic text is not a feature
        return {"FINISHED"}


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

Nothing runs until you press **Run Demo**. <!-- [feature] hint:MAIN_PT_Demo.nothing_runs_until_you_press_run -->

Running it without a selection says *Select an object first to run the demo.* <!-- [feature] msg:DEMO_OT_run.select_an_object_first_to_run -->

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


def test_a_hint_without_a_doc_marker_is_reported(tree):
    _edit(tree.tree_root, "docs/blender_addon/demo.md",
          " <!-- [feature] hint:MAIN_PT_Demo.nothing_runs_until_you_press_run -->", "")
    assert "no doc marker: hint:MAIN_PT_Demo.nothing_runs_until_you_press_run" in tree.check()


def test_a_hint_without_a_code_marker_is_reported(tree):
    _edit(tree.tree_root, "blender_addon/demo.py",
          "        # [feature] hint:MAIN_PT_Demo.nothing_runs_until_you_press_run\n", "")
    assert any(p.startswith("no code marker: hint:MAIN_PT_Demo.nothing_runs") for p in tree.check())


def test_a_new_hint_is_found_and_a_caption_is_not(tree):
    _edit(tree.tree_root, "blender_addon/demo.py", 'layout.label(text="Demo Options")',
          'layout.label(text="Demo Options")\n        layout.label(text="Saving first keeps a copy of the file.")\n'
          '        layout.label(text="Resume from checkpoint:")')
    problems = tree.check()
    assert any(p.startswith("no code marker: hint:MAIN_PT_Demo.saving_first_keeps_a_copy") for p in problems)
    assert not any("resume_from_checkpoint" in p or "demo_options" in p for p in problems)


def test_add_docs_stubs_a_hint_at_the_text_that_says_it(tree):
    _edit(tree.tree_root, "docs/blender_addon/demo.md",
          " <!-- [feature] hint:MAIN_PT_Demo.nothing_runs_until_you_press_run -->", "")
    placed, unplaced = tree.add_docs()
    assert placed == 1 and unplaced == []
    assert "hint:MAIN_PT_Demo.nothing_runs_until_you_press_run" in (
        tree.tree_root / "docs/blender_addon/demo.md").read_text()


def test_a_report_message_without_a_doc_marker_is_reported(tree):
    _edit(tree.tree_root, "docs/blender_addon/demo.md",
          " <!-- [feature] msg:DEMO_OT_run.select_an_object_first_to_run -->", "")
    assert "no doc marker: msg:DEMO_OT_run.select_an_object_first_to_run" in tree.check()


def test_a_new_report_message_is_found_and_a_dynamic_one_is_not(tree):
    _edit(tree.tree_root, "blender_addon/demo.py", "return {\"FINISHED\"}",
          "self.report({\"WARNING\"}, iface_(\"Nothing was moved.\"))\n        return {\"FINISHED\"}")
    problems = tree.check()
    assert any(p.startswith("no code marker: msg:DEMO_OT_run.nothing_was_moved") for p in problems)
    assert not any("str" in p or "context" in p for p in problems)


OVERLAY_SOURCE = '''
def draw_overlay_callback():
    # --- Cache invalidation ---
    key = 1
    # --- Direction previews (gravity, wind) ---
    draw()
'''


def test_an_overlay_section_needs_a_marker_and_a_doc_marker_but_not_the_cache_one(tree):
    folder = tree.tree_root / "blender_addon" / "ui" / "dynamics"
    folder.mkdir(parents=True)
    (folder / "overlay.py").write_text(OVERLAY_SOURCE)
    problems = tree.check()
    assert any(p.startswith("no code marker: overlay:direction_previews") for p in problems)
    assert "no doc marker: overlay:direction_previews" in problems
    assert not any("cache_invalidation" in p for p in problems)
    assert tree.add_code() >= 1
    _edit(tree.tree_root, "docs/blender_addon/demo.md", "Nothing runs until",
          "Gravity and wind arrows. <!-- [feature] overlay:direction_previews -->\n\nNothing runs until")
    assert tree.check() == []


def test_a_node_type_and_a_recipe_need_markers(tree):
    nodes = tree.tree_root / "blender_addon" / "nodes"
    nodes.mkdir()
    (nodes / "catalog.py").write_text('TYPES = [\n    NodeType("math", "Math"),\n]\n')
    (nodes / "recipes.py").write_text('RECIPES = (\n    Recipe("hem", "Hem"),\n)\n')
    problems = "\n".join(tree.check())
    for fid in ("node:math", "recipe:hem"):
        assert f"no code marker: {fid}" in problems
        assert f"no doc marker: {fid}" in problems


def test_the_node_reference_names_every_formula_function_and_variable():
    spec = importlib.util.spec_from_file_location(
        "formula_under_test", ROOT / "blender_addon" / "nodes" / "formula.py")
    formula = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(formula)
    page = (ROOT / "docs" / "blender_addon" / "workflow" / "node_reference.md").read_text()
    section = page.split("## Formulas", 1)[1].split("\n## ", 1)[0]
    quoted = set(re.findall(r"`(\w+)", section))
    names = (set(formula.FUNCTIONS) | formula.FRAME_NAMES | formula.VERTEX_NAMES
             | formula.OBJECT_NAMES | {"pi", "tau", "e"})
    assert not names - quoted, f"node_reference.md does not name {sorted(names - quoted)}"

