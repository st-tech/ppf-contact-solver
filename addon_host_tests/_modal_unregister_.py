"""A module that registers a modal operator ends a running one as it goes.

Blender frees the modal of an unregistered class without calling its
``cancel()``: its timer keeps firing, and an MCP call waiting for a sliced
run is never answered. ``unregister_classes`` calls ``cancel()`` first.
"""

import ast
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"
MODAL_BASES = {"SteppedOperator", "AsyncOperator"}
#: Tells its modal to exit by a flag, before its class goes.
HANDLED = {"core/frame_pump.py"}


def _is_modal(node: ast.ClassDef) -> bool:
    bases = {getattr(b, "id", getattr(b, "attr", "")) for b in node.bases}
    if not node.name.isupper() and "_OT_" not in node.name:
        return False
    return bool(bases & MODAL_BASES) or any(
        isinstance(f, ast.FunctionDef) and f.name == "modal" for f in node.body)


def test_modules_with_a_modal_operator_end_it_before_unregistering():
    bad, seen = [], 0
    for path in sorted(ADDON.rglob("*.py")):
        name = path.relative_to(ADDON).as_posix()
        if name.startswith(("debug/", "lib/")) or name in HANDLED:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if not any(isinstance(n, ast.ClassDef) and _is_modal(n) for n in tree.body):
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "unregister":
                seen += 1
                called = {getattr(c.func, "attr", getattr(c.func, "id", ""))
                          for c in ast.walk(node) if isinstance(c, ast.Call)}
                if "unregister_classes" not in called:
                    bad.append(name)
    assert seen >= 10, f"only {seen} modules with a modal operator were found"
    assert not bad, f"unregister() without unregister_classes(): {bad}"
