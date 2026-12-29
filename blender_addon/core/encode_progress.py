# File: core/encode_progress.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Progress state for the synchronous scene-encode phase.

Encoding the scene (validation, mesh extraction, CBOR) and the click-time
drift check run on Blender's main thread inside the Transfer / Run / Resume /
Update Params operators, a slice per timer tick. Before the upload/build is
even dispatched there is no server status to drive the panel's progress bar,
which is why a heavy scene used to show a frozen cursor with no feedback.

The staged-modal driver in :class:`core.async_op.AsyncOperator` publishes a
``(done, total, label)`` snapshot here; the solver panel renders
it as a labeled progress bar. Only one encode runs at a time: the action
operators gate ``poll()`` on ``not is_active()`` here (``com.busy()`` alone is
not enough, since the engine is only dispatched on the final stage and stays
un-busy for the encode window), so this single-writer module global needs no
locking.
"""

_state = {"active": False, "done": 0, "total": 1, "label": "",
          "fraction": 0.0, "cancel": False}
# Why the latest staged run sent nothing, or "". Kept until the next one: the
# connection's error line, which says it too, is cleared by the next status
# answer of the server.
_refusal = ""


def begin(total: int, label: str = "") -> None:
    """Start a new encode-progress run with ``total`` stages."""
    forget_refusal()
    _state.update(active=True, done=0, total=max(1, int(total)), label=str(label),
                  fraction=0.0, cancel=False)


def update(done: int, label: "str | None" = None) -> None:
    """Advance to ``done`` completed stages; optionally set the status label."""
    _state["done"] = int(done)
    _state["fraction"] = 0.0
    if label is not None:
        _state["label"] = str(label)


def advance(fraction: float) -> None:
    """How far the current stage is, between 0 and 1, for the bar."""
    _state["fraction"] = min(1.0, max(0.0, float(fraction)))


def end() -> None:
    """Clear the run so the panel stops drawing the encode bar."""
    _state.update(active=False, done=0, total=1, label="", fraction=0.0,
                  cancel=False)


def refuse(why: str) -> None:
    """Keep why the staged run under way sends nothing."""
    global _refusal
    _refusal = why


def forget_refusal() -> None:
    global _refusal
    _refusal = ""


def last_refusal() -> str:
    """Why the latest staged run sent nothing, or ""."""
    return _refusal


def is_active() -> bool:
    """True while a staged encode is publishing progress."""
    return bool(_state["active"])


def request_cancel() -> None:
    """Ask the running staged operator to stop at its next tick."""
    if _state["active"]:
        _state["cancel"] = True


def cancel_requested() -> bool:
    return bool(_state["cancel"])


def snapshot() -> "tuple[int, int, str]":
    """``(done, total, label)`` for the UI; ``done`` is stages completed."""
    return (int(_state["done"]), int(_state["total"]), str(_state["label"]))


def factor() -> float:
    """The bar's fill: completed stages plus the current one's share."""
    return min(1.0, (_state["done"] + _state["fraction"]) / _state["total"])
