# File: addon_host_tests/_operator_execute_rechecks_poll_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every operator whose poll can refuse starts its execute with that same poll.
#
# Blender does not run an operator's poll again when a file browser or a
# dialog is accepted, so the state can have changed between the click and the
# OK (a run started, the server went away, a capture began). An execute that
# does not look again then acts on a state its poll refuses. The add-on makes
# execute begin with the poll through one class decorator,
# ``core.availability.refuse_when_unavailable``.
#
#   * Source scan: every operator class of the add-on with a poll and an
#     execute (its own or inherited, mixins and in-tree bases followed) carries
#     the decorator on itself or on the class that defines the execute it
#     runs, or is in EXEMPT with a reason. A new operator with neither fails
#     here.
#   * Behaviour: the decorator refuses with an error report and CANCELLED and
#     runs nothing when the poll is false, runs the original execute when it
#     is true, and judges a subclass by the subclass's own poll.

from __future__ import annotations

import ast
from pathlib import Path

from conftest import ADDON_ROOT, load_addon_module

# Operator classes whose execute may run in a state their poll refuses, with
# the reason. Empty: none is known.
EXEMPT: dict[str, str] = {}

_SKIP_DIRS = {"debug", "tests", "proofs", "__pycache__"}


def _classes():
    found: dict[str, list[tuple[Path, ast.ClassDef]]] = {}
    for path in ADDON_ROOT.rglob("*.py"):
        if _SKIP_DIRS & set(path.relative_to(ADDON_ROOT).parts):
            continue
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.ClassDef):
                found.setdefault(node.name, []).append((path, node))
    return found


def _base_classes_of(node, classes):
    out = [node]
    for base in node.bases:
        name = ast.unparse(base)
        if name in classes and len(classes[name]) == 1:
            out.extend(_base_classes_of(classes[name][0][1], classes))
    return out


def _methods(node):
    return {m.name for m in node.body if isinstance(m, ast.FunctionDef)}


def _decorated(node):
    return any(
        ast.unparse(d) == "refuse_when_unavailable" for d in node.decorator_list
    )


def _is_operator(chain):
    names = [ast.unparse(b) for c in chain for b in c.bases]
    if any("Panel" in n for n in names):
        return False
    return any("Operator" in n or "ExportHelper" in n for n in names)


def _operators_with_poll_and_execute():
    classes = _classes()
    for name, entries in sorted(classes.items()):
        for path, node in entries:
            chain = _base_classes_of(node, classes)
            if not _is_operator(chain):
                continue
            if not any("poll" in _methods(c) for c in chain):
                continue
            definers = [c for c in chain if "execute" in _methods(c)]
            if not definers:
                continue
            # The decorator wraps the execute its class inherits, so one on any
            # class between the operator and the definer guards it.
            guards = chain[:chain.index(definers[0]) + 1]
            yield name, path, node, guards


def test_every_operator_with_a_poll_rechecks_it_in_execute():
    missing = []
    seen = 0
    for name, path, node, guards in _operators_with_poll_and_execute():
        seen += 1
        if name in EXEMPT:
            assert EXEMPT[name].strip(), f"{name}: an exemption needs a reason"
            continue
        if not any(map(_decorated, guards)):
            missing.append(f"{path.relative_to(ADDON_ROOT)}: {name}")
    assert seen > 60, "the scan found too few operators; it is not reading the tree"
    assert not missing, (
        "operators whose execute can run in a state their poll refuses "
        "(decorate with @refuse_when_unavailable or add an EXEMPT reason):\n  "
        + "\n  ".join(missing)
    )


def test_exemptions_name_real_operators():
    names = {n for n, *_ in _operators_with_poll_and_execute()}
    stale = sorted(set(EXEMPT) - names)
    assert not stale, f"EXEMPT names no operator with a poll and an execute: {stale}"


def _decorator():
    return load_addon_module("core.availability").refuse_when_unavailable


class _Op:
    bl_label = "Thing"
    allowed = False

    def __init__(self):
        self.reports = []
        self.ran = 0

    def report(self, kinds, message):
        self.reports.append((kinds, message))

    @classmethod
    def poll(cls, context):
        return cls.allowed

    def execute(self, context):
        self.ran += 1
        return {"FINISHED"}


def test_refuses_with_an_error_and_runs_nothing():
    refuse = _decorator()

    class Op(_Op):
        allowed = False

    refuse(Op)
    op = Op()
    assert op.execute(None) == {"CANCELLED"}
    assert op.ran == 0
    assert [k for k, _ in op.reports] == [{"ERROR"}]
    assert "Thing" in op.reports[0][1]


def test_runs_the_original_when_the_poll_allows():
    refuse = _decorator()

    class Op(_Op):
        allowed = True

    refuse(Op)
    op = Op()
    assert op.execute(None) == {"FINISHED"}
    assert op.ran == 1 and op.reports == []


def test_a_subclass_is_judged_by_its_own_poll():
    refuse = _decorator()

    class Base(_Op):
        allowed = True

    refuse(Base)

    class Sub(Base):
        allowed = False

    op = Sub()
    assert op.execute(None) == {"CANCELLED"} and op.ran == 0
    ok = Base()
    assert ok.execute(None) == {"FINISHED"} and ok.ran == 1


def test_a_stand_in_self_is_judged_by_the_decorated_class():
    refuse = _decorator()

    class Op(_Op):
        allowed = False

    refuse(Op)

    class Stub:
        reports: list = []

        def report(self, kinds, message):
            self.reports.append(kinds)

    assert Op.execute(Stub(), None) == {"CANCELLED"}
