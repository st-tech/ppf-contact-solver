# License: GPL-3.0-or-later
"""MCP Task Processing System for thread-safe Blender operations with integrated decorator support.

A request thread posts a task, Blender's main thread runs it from a timer, and
the request thread collects the result. A task is queued, running, holding a
result its reader has not collected, or gone. No result is ever dropped on a
timer, which would drop it under a reader that is merely slow to be scheduled.
It leaves in one of these ways:

- its reader collects the result (``try_get_mcp_result``);
- its reader cancels it (``cancel_mcp_task``): a queued task never runs, a
  call encoding the scene stops as at the panel's Cancel, with nothing sent,
  any other running one finishes, and its result is discarded;
- its reader goes away without cancelling it (``orphan_mcp_task``): it still
  runs, and its result is discarded;
- the server stops (``refuse_queued_tasks``): a task that has not started
  never runs, and its reader is refused with the protocol error a request
  arriving after Stop gets, never with a tool result.

A call that answers later (``deferred``) stays running until it does, and no
other call starts meanwhile, with one exception: ``abort_operation`` while the
scene is being encoded. It is the panel's Cancel, which the user can press
then, and waiting its turn would run it after the scene had been sent.
"""

import threading
import time

from ..core import encode_progress
from .deferred import Deferred, allowing
from .integration import get_integrated_handlers, initialize_integrated_system
from .listener import stopped_error
from .undo_steps import history_moves, run_recorded


# MCP Task Processing System (keep existing task system)
_mcp_task_queue = []
_mcp_results = {}
_mcp_running: set = set()
_mcp_lock = threading.Lock()
_mcp_task_id_counter = 0
# The call whose reply is still coming, while there is one. Main thread only.
_answering: str | None = None
# The calls that do not wait for it while it encodes.
_BESIDE_AN_ENCODE = frozenset({"abort_operation"})

# What Stop leaves for a call it refused before it ran. It is not a result:
# a CallToolResult, even one with isError, says the tool ran. The reader
# raises the stopped protocol error for it instead, the same answer a call
# arriving after Stop gets, so the client cannot tell the two apart by timing.
STOPPED = object()

# Unfinished tasks whose result nobody will read: cancelled while running, or
# left by a reader that went away. Each is dropped when its task finishes, so
# neither set outlives the calls it names.
_cancelled_tasks: set = set()
_orphaned_tasks: set = set()

# How to stop the work of a running call that answers later, by task id.
_stoppers: dict = {}

# A client that has just called is likely to call again. For this long after
# the last call ran, the timer comes back every _BUSY_WAIT_S, so the next call
# does not sit out an idle tick (250 ms, the whole wait of a client that calls
# one tool after another).
_BUSY_FOR_S = 10.0
_BUSY_WAIT_S = 0.02
_last_served: float | None = None
# How long one tick goes on starting queued calls.
_TICK_BUDGET_S = 0.05


def timer_wait_time(idle: float) -> float:
    """How long the timer that runs the calls should wait: *idle*, or less
    while a call is queued or one ran just now."""
    with _mcp_lock:
        queued = bool(_mcp_task_queue)
    recent = (_last_served is not None
              and time.monotonic() - _last_served < _BUSY_FOR_S)
    return min(idle, _BUSY_WAIT_S) if queued or recent else idle


def post_mcp_task(task_type, args, listener=None, local=False):
    """Post a task to be processed by the Blender timer in the main thread.

    *listener* is the server run the request belongs to; a task of a stopped
    one is refused rather than queued. A *local* task is the add-on's own, a
    step of a graph's actions, which stopping the server does not refuse.
    """
    global _mcp_task_id_counter

    with _mcp_lock:
        if listener is not None and listener.closed:
            raise stopped_error()
        _mcp_task_id_counter += 1
        task_id = f"mcp_task_{_mcp_task_id_counter}"

        task = {
            "id": task_id,
            "type": task_type,
            "args": args,
            "timestamp": time.time(),
            "local": local,
        }

        _mcp_task_queue.append(task)

    return task_id


def try_get_mcp_result(task_id):
    """Take the result of *task_id* if it is ready.

    Returns ``(True, result)`` once, then ``(False, None)`` forever after, so
    a caller that polls can tell "not finished yet" from "finished and already
    collected". This is what lets a transport wait on a long tool call without
    committing to a fixed deadline up front. A task Stop refused before it
    ran raises the stopped ``ProtocolError`` instead of returning.
    """
    with _mcp_lock:
        if task_id not in _mcp_results:
            return False, None
        result = _mcp_results.pop(task_id)
    if result is STOPPED:
        raise stopped_error()
    return True, result


def mcp_task_pending(task_id) -> bool:
    """Whether *task_id* is still queued or running."""
    with _mcp_lock:
        return task_id in _mcp_running or any(
            task["id"] == task_id for task in _mcp_task_queue
        )


def mcp_task_running(task_id) -> bool:
    """Whether the call *task_id* is at work: taken off the queue and not yet
    answered. False while it waits its turn, and once its result is ready."""
    with _mcp_lock:
        return task_id in _mcp_running


def preparing_step(task_id) -> str:
    """The step of the scene encode the call *task_id* is in, and how full the
    panel's bar is, or "" while it is in none. Any thread.

    While such a call encodes, no other call is answered but the cancel, so
    its progress notifications are where a client can read what the panel
    shows.
    """
    if _answering != task_id or not encode_progress.is_active():
        return ""
    label = encode_progress.snapshot()[2]
    return f"{label} {encode_progress.factor():.0%}"


def _take_queued(task_id) -> bool:
    """Remove *task_id* from the queue. The caller holds ``_mcp_lock``."""
    for index, task in enumerate(_mcp_task_queue):
        if task["id"] == task_id:
            del _mcp_task_queue[index]
            return True
    return False


def cancel_mcp_task(task_id):
    """Drop *task_id*, whether it is queued, running, or already finished.

    Returns True when it was still queued, so it never ran. A queued task is
    removed before it runs. A call encoding the scene has its own encode
    stopped. Any other task in flight is allowed to finish on the main thread,
    and its result is discarded rather than left for a reader that has gone
    away.
    """
    with _mcp_lock:
        if _take_queued(task_id):
            _orphaned_tasks.discard(task_id)
            return True
        if task_id in _mcp_running:
            _cancelled_tasks.add(task_id)
        _mcp_results.pop(task_id, None)
        stop = _stoppers.get(task_id)
    if stop is not None:
        stop()
    return False


def drop_mcp_task(task_id) -> None:
    """Say that *task_id* is no longer wanted, leaving work it has started: a
    queued task never runs, a running one finishes and its result is dropped."""
    with _mcp_lock:
        if _take_queued(task_id):
            return
    orphan_mcp_task(task_id)


def _hold_stopper(task_id, stop) -> None:
    """Keep the way to stop *task_id*, and use it now if the call was
    cancelled while it was starting."""
    with _mcp_lock:
        _stoppers[task_id] = stop
        cancelled = task_id in _cancelled_tasks
    if cancelled:
        stop()


def orphan_mcp_task(task_id):
    """Say that nobody will read *task_id*'s result, without cancelling it.

    The initialize era does not read a dropped connection as a cancellation,
    so such a call still runs; only its result has nowhere to go. A task
    already collected or cancelled is left as it is.
    """
    with _mcp_lock:
        queued = any(task["id"] == task_id for task in _mcp_task_queue)
        if task_id not in _cancelled_tasks and (queued or task_id in _mcp_running):
            _orphaned_tasks.add(task_id)
        _mcp_results.pop(task_id, None)


def refuse_queued_tasks():
    """Refuse every task that has not started, and drop it.

    Called when the server stops. A queued call would otherwise run after
    Stop, or, with the queue simply cleared, leave its reader waiting for a
    result that never comes.
    """
    with _mcp_lock:
        for task in _mcp_task_queue:
            task_id = task["id"]
            if task["local"]:
                continue
            if task_id in _orphaned_tasks:
                _orphaned_tasks.discard(task_id)
                continue
            _mcp_results[task_id] = STOPPED
        _mcp_task_queue[:] = [task for task in _mcp_task_queue if task["local"]]


def _take_next_task(kinds=None):
    """Move the oldest queued task (of *kinds*, when given) to running and
    return it, or None."""
    with _mcp_lock:
        for index, task in enumerate(_mcp_task_queue):
            if kinds is None or task["type"] in kinds:
                del _mcp_task_queue[index]
                _mcp_running.add(task["id"])
                return task
        return None


def _finish_task(task_id, result):
    """Store a running task's result, unless its reader has gone away."""
    with _mcp_lock:
        _mcp_running.discard(task_id)
        _stoppers.pop(task_id, None)
        if task_id in _cancelled_tasks or task_id in _orphaned_tasks:
            _cancelled_tasks.discard(task_id)
            _orphaned_tasks.discard(task_id)
            return
        _mcp_results[task_id] = result


def _finish_later(task_id, result):
    """Store the reply of a call that answered later, and free the queue."""
    global _answering, _last_served
    if _answering == task_id:
        _answering = None
    _finish_task(task_id, result)
    _last_served = time.monotonic()


def _run_task(task, deferrable: bool):
    """The reply of *task*, run now: its result, or a ``Deferred`` of it."""
    try:
        with allowing(deferrable, task["type"]):
            return _execute_blender_task(task["type"], task["args"])
    except BaseException as e:  # noqa: BLE001 - see below
        # SystemExit and KeyboardInterrupt too. Let out of a timer, the
        # first quits Blender and the second removes the timer that runs
        # every later call, so a script's ``sys.exit()`` must end its own
        # call and nothing else.
        return {"status": "error", "message": f"{type(e).__name__}: {e}"}


def process_mcp_tasks(deferrable: bool = False):
    """Process MCP tasks in the main thread. Called by Blender timer.

    *deferrable* says the caller's event loop keeps turning between calls of
    this, so a call may answer on a later turn.
    """
    # At most the calls queued when this began, so a client that keeps posting
    # cannot hold the main thread for good. Each one is taken off the queue
    # only as it starts, so a call cancelled, or refused by a Stop, while it
    # waits behind an earlier one never runs.
    # They also share the tick's time: once it is spent, the interface gets a
    # turn and the calls left run on the next tick.
    global _last_served, _answering
    if _answering is not None:
        with _mcp_lock:
            budget = len(_mcp_task_queue)
        for _ in range(budget):
            if not encode_progress.is_active():
                return
            task = _take_next_task(_BESIDE_AN_ENCODE)
            if task is None:
                return
            _finish_task(task["id"], _run_task(task, False))
            _last_served = time.monotonic()
        return
    with _mcp_lock:
        budget = len(_mcp_task_queue)
    deadline = time.monotonic() + _TICK_BUDGET_S

    for _ in range(budget):
        task = _take_next_task()
        if task is None:
            return
        moves = history_moves()
        result = _run_task(task, deferrable)
        if isinstance(result, Deferred):
            _answering = task_id = task["id"]
            _hold_stopper(task_id, result.cancel)
            result.then(lambda reply, task_id=task_id: _finish_later(task_id, reply))
            return
        _finish_task(task["id"], result)
        _last_served = time.monotonic()
        # A file loaded by that call (a script can) leaves the context without
        # a window or a screen until Blender's event loop has run, so the
        # calls behind it wait for the next tick.
        if history_moves() != moves or _last_served >= deadline:
            return


def _execute_blender_task(task_type, args):
    """Execute a Blender task in the main thread where bpy access is safe."""
    handlers = get_integrated_handlers()
    handler = handlers.get(task_type)
    if handler:
        return run_recorded(task_type, handler, args)
    return {"status": "error", "message": f"Unknown task type: {task_type}"}


# Initialize the integrated system on module load
initialize_integrated_system()
