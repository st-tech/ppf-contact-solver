# File: _mcp_canceled_press_replies_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A canceled sliced MCP tool answers with why it ended. The name it raises that
# with was once imported nowhere, so the caller got a NameError.

import contextlib
import importlib
import sys
import types
from pathlib import Path

import pytest

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"
PKG = "_cancel_reply_addon"


class MCPError(Exception):
    pass


class _Owner:
    last = None

    def __init__(self, done, **_):
        self.done, self.taken, self.cancel = done, True, lambda: None
        _Owner.last = self


def _stub_module(name, **values):
    module = types.ModuleType(name)
    module.__dict__.update(values)
    return module


@pytest.fixture
def deferred(monkeypatch):
    window = object()
    context = types.SimpleNamespace(
        window=window, window_manager=types.SimpleNamespace(windows=[window]),
        temp_override=lambda **_: contextlib.nullcontext())
    stubs = {
        "bpy": _stub_module("bpy", context=context, app=types.SimpleNamespace(background=False)),
        PKG: _stub_module(PKG, __path__=[str(ADDON)]),
        f"{PKG}.mcp": _stub_module(f"{PKG}.mcp", __path__=[str(ADDON / "mcp")]),
        f"{PKG}.i18n": _stub_module(f"{PKG}.i18n", __path__=[]),
        f"{PKG}.i18n.text": _stub_module(f"{PKG}.i18n.text", iface_=lambda s: s),
        f"{PKG}.core": _stub_module(f"{PKG}.core", __path__=[]),
        f"{PKG}.core.stepped_op": _stub_module(
            f"{PKG}.core.stepped_op", StepOwner=_Owner,
            owned_by=lambda owner: contextlib.nullcontext()),
        f"{PKG}.mcp.undo_steps": _stub_module(f"{PKG}.mcp.undo_steps", mark_written=lambda: None),
        f"{PKG}.mcp.decorators": _stub_module(f"{PKG}.mcp.decorators", MCPError=MCPError),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    yield importlib.import_module(f"{PKG}.mcp.deferred")
    sys.modules.pop(f"{PKG}.mcp.deferred", None)


@pytest.mark.parametrize("stale, wrote, said", [
    (False, False, "canceled; nothing was changed"),
    (False, True, "what it had already done stays"),
    (True, False, "The operation was canceled"),
])
def test_a_canceled_press_replies_with_the_reason(deferred, stale, wrote, said):
    replies = []

    def answer(work):
        try:
            value = work()
            return value if isinstance(value, deferred.Deferred) else {"value": value}
        except MCPError as exc:
            return {"error": str(exc)}

    def steps():
        yield deferred.Press(lambda *a, **k: {"RUNNING_MODAL"})

    with deferred.allowing(True, "tool"):
        call = deferred.drive(steps(), "tool", contextlib.nullcontext, answer)
    call.then(replies.append)
    _Owner.last.done(types.SimpleNamespace(
        canceled=True, stale=stale, wrote=wrote, error="", raised=None, result=None))
    assert said in replies[0]["error"]
