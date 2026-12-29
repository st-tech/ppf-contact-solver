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
import inspect
import sys
import traceback

from ..i18n.text import iface_

# Whether the call being executed may answer later, and which tool it is. Set
# by ``task_system`` around each call, on the main thread.
_allowed = False
_tool = None


def allowed() -> bool:
    """Whether the call being executed may hand back a :class:`Deferred`."""
    import bpy  # pyright: ignore

    return (_allowed and not bpy.app.background
            and len(bpy.context.window_manager.windows) > 0)


@contextlib.contextmanager
def allowing(value: bool, tool: str | None = None):
    global _allowed, _tool
    before, _allowed, _tool, tool_before = _allowed, value, tool, _tool
    try:
        yield
    finally:
        _allowed, _tool = before, tool_before


class Press:
    """A sliced operator (``core.stepped_op``) a tool presses, yielded by a
    handler written as a generator, which is sent the result set back and
    raises and returns as if it had called the operator itself.

    Inside the call it runs in one go, within *inline*.

    ``before`` and ``after`` are what the handler reads of the scene on either
    side of the operator, as functions returning step generators: they run
    with the operator, so they are sliced with it, and ``after`` runs only when
    the operator ended FINISHED.

    An exception inside the operator reaches the handler as the RuntimeError
    ``bpy.ops`` words with the traceback and a ``Location:``, which is the line
    that yields the press.
    """

    def __init__(self, op, *, inline=contextlib.nullcontext, before=None,
                 after=None, **kwargs):
        self.op = op
        self.inline = inline
        self.before = before
        self.after = after
        self.kwargs = kwargs
        site = sys._getframe(1)
        self.site = f"{site.f_code.co_filename}:{site.f_lineno}"

    def call(self) -> set:
        from ..core.stepped import drain
        from ..core.stepped_op import read_after

        with self.inline():
            if self.before is not None:
                drain(self.before())
            status = self.op("EXEC_DEFAULT", **self.kwargs)
            drain(read_after(self.after, status))
            return status

    def located(self, exc: BaseException) -> BaseException:
        """*exc* as ``bpy.ops`` raised it, its ``Location:`` naming the site."""
        if isinstance(exc, RuntimeError):
            head, mark, _ = str(exc).rpartition("\nLocation: ")
            if mark:
                exc.args = (f"{head}{mark}{self.site}\n",)
        return exc

    def raised(self, exc: BaseException) -> RuntimeError:
        """The RuntimeError ``bpy.ops`` would have raised for *exc*, which
        ended a slice of the modal. Its frames are the modal's."""
        return RuntimeError(
            "Error: Python: " + "".join(traceback.format_exception(exc))
            + f"Location: {self.site}\n")


def run_inline(value):
    """*value*, or what the generator *value* returns with every
    :class:`Press` run in the call (a script, the Python API)."""
    if not inspect.isgenerator(value):
        return value
    try:
        press = next(value)
        while True:
            try:
                status = press.call()
            except BaseException as exc:
                press = value.throw(press.located(exc))
            else:
                press = value.send(status)
    except StopIteration as stop:
        return stop.value


def drive(steps, tool: str, around, answer):
    """The reply of the handler *tool*, a generator *steps* yielding one
    :class:`Press`: ``answer(work)`` words what ``work()`` returns or raises.

    Where the event loop turns between the calls, a press that does not end
    in its first slice goes on from the operator's modal, and the reply is a
    :class:`Deferred`; otherwise it runs inside this call. *around* is entered
    around each slice and the rest of the handler.
    """
    if not allowed() or _tool != tool:
        return answer(lambda: run_inline(steps))

    import bpy  # pyright: ignore

    from ..core.stepped_op import StepOwner, owned_by
    from .undo_steps import mark_written

    call = None
    press = None

    def resume(step):
        try:
            step()
        except StopIteration as stop:
            return stop.value
        steps.close()
        raise RuntimeError(f"{tool} pressed a second operator")

    def done(outcome) -> None:
        # Here, as decorators imports this module.
        from .decorators import MCPError

        with around():
            if outcome.wrote and (outcome.canceled or outcome.error
                                  or outcome.raised is not None):
                mark_written()
            if outcome.canceled:
                if outcome.stale:
                    reason = "The operation was canceled"
                elif outcome.wrote:
                    reason = ("The operation was canceled; what it had already "
                              "done stays")
                else:
                    reason = "The operation was canceled; nothing was changed"

                def work():
                    # An undo or a file load took the data the handler holds.
                    with contextlib.suppress(Exception):
                        steps.close()
                    raise MCPError(reason)
            elif outcome.raised is not None:
                def work():
                    error = press.raised(outcome.raised)
                    if outcome.error:
                        error = RuntimeError(f"{outcome.error}{error}")
                    return resume(lambda: steps.throw(error))
            elif outcome.error:
                def work():
                    return resume(lambda: steps.throw(RuntimeError(outcome.error)))
            else:
                def work():
                    return resume(lambda: steps.send(outcome.result))
            result = answer(work)
        call.resolve(result)

    def first():
        nonlocal call, press
        try:
            press = next(steps)
        except StopIteration as stop:
            return stop.value
        owner = StepOwner(done, around=around, before=press.before,
                          after=press.after)
        # The pump runs from a timer, whose context names no window.
        window = bpy.context.window or bpy.context.window_manager.windows[0]
        try:
            with bpy.context.temp_override(window=window), owned_by(owner):
                status = press.op("EXEC_DEFAULT", **press.kwargs)
        except BaseException as exc:
            error = press.located(exc)
            return resume(lambda: steps.throw(error))
        if not owner.taken:
            return resume(lambda: steps.send(status))
        call = Deferred(owner.cancel)
        return call

    return answer(first)


class Deferred:
    """The reply of a call still under way: :meth:`resolve` it once.

    *cancel* stops the work the reply waits for, from any thread.
    """

    def __init__(self, cancel):
        self.cancel = cancel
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
        mapped = Deferred(self.cancel)
        self.then(lambda result: mapped.resolve(convert(result)))
        return mapped


def press_staged(press, reply, failed, around, drift_texts=None) -> Deferred:
    """Start a staged operator with *press* and return the reply to come.

    *reply* answers a run whose stages all ran; ``failed(level, text, own)``
    one that ended first, ``own`` saying that the text is already in the
    tool's words. Both are called inside *around*, as each tick of the stages
    is, and a *press* that raises is the caller's refusal now. *press* returns
    the operator's result set: one that started no staged run has ended.
    """
    from ..core.async_op import StageOwner, owned_by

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
    call = Deferred(owner.cancel)
    with owned_by(owner):
        status = press()
    # No staged run took the owner, so nothing else will end the call.
    if not owner.taken:
        with around():
            failure = (
                ("ERROR", iface_("The operation was canceled without saying why"))
                if "CANCELLED" in status else None)
        done(failure)
    return call
