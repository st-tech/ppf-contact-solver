# File: deferred.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""A tool call whose reply is ready only after some turns of the event loop.

A tool that encodes the scene would hold Blender's main thread for the whole
encode, so it presses the panel's staged operator instead and hands back a
:class:`Deferred`. The call stays the running one, so the calls queued behind
it wait for it as they wait for any call, and its reply is sent when the
operator ends.

Only the console timer's pump can defer: without an event loop the operator is
never ticked, so a call made by a script, a driver or a background Blender runs
its stages inside the call, and its reply is the same.
"""


import contextlib

# Whether the call being executed may answer later. Set by ``task_system``
# around each call, on the main thread.
_allowed = False


def allowed() -> bool:
    """Whether the call being executed may hand back a :class:`Deferred`."""
    import bpy  # pyright: ignore

    return (_allowed and not bpy.app.background
            and len(bpy.context.window_manager.windows) > 0)


@contextlib.contextmanager
def allowing(value: bool):
    global _allowed
    before, _allowed = _allowed, value
    try:
        yield
    finally:
        _allowed = before


class Deferred:
    """The reply of a call still under way: :meth:`resolve` it once."""

    def __init__(self):
        self._resolved = False
        self._result = None
        self._then = []

    def resolve(self, result) -> None:
        if self._resolved:
            return
        self._resolved = True
        self._result = result
        listeners, self._then = self._then, []
        for listener in listeners:
            listener(result)

    def then(self, listener) -> None:
        """Call *listener* with the reply, now if it is already there."""
        if self._resolved:
            listener(self._result)
        else:
            self._then.append(listener)

    def map(self, convert) -> "Deferred":
        """The reply put through *convert*."""
        mapped = Deferred()
        self.then(lambda result: mapped.resolve(convert(result)))
        return mapped


def press_staged(press, reply, failed, around, drift_texts=None) -> Deferred:
    """Start a staged operator with *press* and return the reply to come.

    *reply* answers a run whose stages all ran; ``failed(level, text, own)``
    one that ended first, ``own`` saying that the text is already in the
    tool's words. Both are called inside *around*, as each tick of the stages
    is, and a *press* that raises is the caller's refusal now.
    """
    from ..core.async_op import StageOwner, owned_by

    call = Deferred()

    def done(failure) -> None:
        with around():
            try:
                if failure is None:
                    result = reply()
                else:
                    level, text = failure
                    own = owner.own_refusal is not None and text == owner.own_refusal
                    result = failed(level, text, own)
            except Exception as exc:  # noqa: BLE001 - it is the call's answer
                result = {"status": "error",
                          "message": f"{type(exc).__name__}: {exc}"}
        call.resolve(result)

    owner = StageOwner(done, around=around, drift_texts=drift_texts)
    with owned_by(owner):
        press()
    return call
