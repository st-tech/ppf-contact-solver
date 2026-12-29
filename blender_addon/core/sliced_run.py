# File: core/sliced_run.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""The staged steps of an operator, run a slice per timer tick.

An encode reads the scene over many ticks, between which Blender's event loop
runs: the viewport moves and panels redraw. What the stages read has to be one
scene, so the operator ends, sending nothing, when something moves or reshapes
an object or changes the frame between two slices, or saves the file while a
stage holds the timeline. Undo, a switched scene and a changed group are
refused by the operator itself (``async_op.AsyncOperator``).
"""


import time

import bpy  # pyright: ignore

from .utils import HeldReads

# How long one tick works before it hands the interface back.
SLICE_SECONDS = 0.05
# What steps yield when they wait for something and have no work to go on with.
WAIT = "wait"


class SceneWatch:
    """What happens to the scene between the slices of one operator's stages:
    from its first slice to its last stage, not only within one stage."""

    def __init__(self, context):
        self.scene = context.scene
        self.stale = ""
        # The stage run holding the timeline, while there is one.
        self.run = None
        self.inside = False
        self._frame = None
        bpy.app.handlers.depsgraph_update_post.append(self._on_update)
        bpy.app.handlers.save_pre.append(self._on_save)

    def _on_update(self, _scene, depsgraph=None):
        # Updates the slices themselves cause (stepping frames) arrive inside
        # them; one that arrives between two is somebody else's edit.
        if self.inside or depsgraph is None:
            return
        for update in depsgraph.updates:
            if (isinstance(update.id, bpy.types.Object)
                    and (update.is_updated_geometry
                         or update.is_updated_transform)):
                self.stale = "edit"

    def _on_save(self, *_args):
        # The file must not be written with the timeline where an encode
        # holds it, so that encode ends first and puts the frame back. Only
        # its steps: taking this handler off its list while Blender walks the
        # list would skip the handler after it.
        if self.run is not None:
            self.stale = "save"
            self.run.end()

    def mark(self) -> None:
        """Take the frame now shown as the one the next slice expects. Steps
        ended by an undo or a file load are left after their scene is gone,
        and then there is no frame to take."""
        try:
            self._frame = (self.scene.frame_current, self.scene.frame_subframe)
        except ReferenceError:  # the scene was freed by an undo or a load
            self._frame = None

    def moved(self) -> bool:
        """Whether the frame changed since the last slice."""
        return (self._frame is not None
                and (self.scene.frame_current,
                     self.scene.frame_subframe) != self._frame)

    def close(self) -> None:
        """Drop the handlers. Safe to call again."""
        for handlers, fn in (
            (bpy.app.handlers.depsgraph_update_post, self._on_update),
            (bpy.app.handlers.save_pre, self._on_save),
        ):
            if fn in handlers:
                handlers.remove(fn)


class SlicedRun:
    """The generator *steps*, advanced by :meth:`advance` under *watch*."""

    def __init__(self, watch, steps):
        self.watch = watch
        self.steps = steps
        self.reads = HeldReads()
        self.done = False
        self.result = None
        self.count = 0

    def advance(self, seconds: "float | None" = SLICE_SECONDS) -> bool:
        """Run steps for *seconds* (to the end when None). True once the
        generator has returned, with what it returned in ``result``."""
        deadline = None if seconds is None else time.monotonic() + seconds
        self.watch.run = self
        self.watch.inside = True
        try:
            with self.reads:
                while not self.done:
                    try:
                        signal = next(self.steps)
                    except StopIteration as finished:
                        self.done = True
                        self.result = finished.value
                        self.watch.run = None
                        continue
                    if signal == WAIT:
                        if deadline is None:
                            time.sleep(0.02)
                            continue
                        return False
                    self.count += 1
                    if deadline is not None and time.monotonic() >= deadline:
                        return False
                return True
        finally:
            self._leave()

    def end(self) -> None:
        """Stop the steps, running their ``finally`` blocks (which put the
        timeline back). Safe to call again."""
        self.watch.run = None
        self.watch.inside = True
        try:
            with self.reads:
                self.steps.close()
        finally:
            self._leave()

    def _leave(self) -> None:
        # A frame set here can leave the view layer to evaluate; done now,
        # its update is this slice's and not a later edit.
        try:
            layer = bpy.context.view_layer
            if layer is not None:
                layer.update()
        finally:
            self.watch.inside = False
            self.watch.mark()
