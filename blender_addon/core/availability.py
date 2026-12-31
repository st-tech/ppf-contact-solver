# File: availability.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""One predicate for an operator's availability: its poll.

Blender asks an operator's poll before it runs it, but not again when the run
waits behind a dialog or a file browser (``invoke_props_dialog``,
``invoke_confirm``, ``fileselect_add``): the state can change between the click
and the OK (a run starts, the server goes away, a capture begins, the object is
deleted). An ``execute`` that did not look again then acted on a state its own
poll refuses.

``refuse_when_unavailable`` makes ``execute`` begin with the same ``poll``,
applied to the class, so the two cannot name different conditions. A refusal is
an error report and ``CANCELLED`` with nothing changed.
"""

import functools
import sys

from ..i18n.text import iface_

# The buttons that record something on the scene without being an undo step:
# an upload, a run's frames, the file and entry a profile was saved to, the
# record of a notebook. Every other operator that writes the file is "UNDO".
_RECORDS_ON_SCENE = frozenset({
    "debug.transfer_without_build", "object.save_material_profile",
    "object.save_pin_profile", "scene.save_scene_profile",
    "solver.clear_animation", "solver.fetch_remote_data",
    "solver.jupyter_delete", "solver.jupyter_export", "solver.resume",
    "solver.resume_from", "solver.run", "solver.transfer",
    "solver.update_params", "ssh.save_profile",
})


def linked_scene_reason(scene) -> str:
    """Why nothing may be written to *scene*, or an empty string.

    Blender takes a write to a scene linked from another .blend and drops it
    when the file is saved.
    """
    if scene is None or scene.is_editable:
        return ""
    return iface_(
        "The scene '{scene}' is linked from another .blend and cannot be "
        "edited, so this would be lost when the file is reopened. Show a "
        "scene of this file, or make this one local, first."
    ).format(scene=scene.name)


def require_editable_scene() -> None:
    """Raise ``ValueError`` when the scene shown keeps no write: the gate of
    the Python API's direct writes."""
    import bpy  # pyright: ignore

    reason = linked_scene_reason(bpy.context.scene)
    if reason:
        raise ValueError(reason)


def _declared(cls, name):
    """The class attribute *name* as the nearest class of the MRO declares it,
    or None."""
    for klass in cls.__mro__:
        if name in klass.__dict__:
            return klass.__dict__[name]
    return None


def _writes_nothing_shown(cls, context) -> bool:
    """Whether this run of the operator leaves the scene shown alone: Populate
    into a new scene."""
    if cls.__dict__.get("bl_idname") != "examples.populate":
        return False
    from ..ui.examples import get_state

    return get_state(context).target == "NEW"


def _guard(cls) -> None:
    inner_poll = _declared(cls, "poll")
    inner_execute = cls.execute

    def poll(owner, context):
        reason = linked_scene_reason(context.scene)
        if reason and not _writes_nothing_shown(cls, context):
            owner.poll_message_set(reason)
            return False
        if inner_poll is None:
            return True
        return inner_poll.__get__(None, owner)(context)

    @functools.wraps(inner_execute)
    def execute(self, context):
        # Looked at again: a run behind a dialog can find another scene shown.
        reason = linked_scene_reason(context.scene)
        if reason and not _writes_nothing_shown(cls, context):
            self.report({"ERROR"}, reason)
            return {"CANCELLED"}
        return inner_execute(self, context)

    cls.poll = classmethod(poll)
    cls.execute = execute
    cls._ppf_scene_guarded = True


def guard_scene_writes(package: str) -> None:
    """Make every operator of *package* that writes the file refuse on a
    linked scene. Called before the classes are registered."""
    import bpy  # pyright: ignore

    found = {
        value
        for name, module in list(sys.modules.items())
        if name.startswith(package + ".") and module is not None
        for value in list(vars(module).values())
        if isinstance(value, type) and issubclass(value, bpy.types.Operator)
        and value.__module__.startswith(package + ".")
    }
    for cls in found:
        guard_scene_write(cls)


def guard_scene_write(cls) -> None:
    """:func:`guard_scene_writes` for one operator class, for a class built
    while registering, which that sweep cannot find."""
    idname = cls.__dict__.get("bl_idname")
    if idname is None or "_ppf_scene_guarded" in cls.__dict__:
        return
    options = _declared(cls, "bl_options")
    if idname in _RECORDS_ON_SCENE or (options and "UNDO" in options):
        _guard(cls)


def refuse_when_unavailable(cls):
    """Class decorator: ``execute`` refuses whenever the class's poll does."""
    inner = cls.execute

    @functools.wraps(inner)
    def execute(self, context):
        # A subclass that only overrides poll is judged by its own poll.
        owner = type(self) if isinstance(self, cls) else cls
        if not owner.poll(context):
            # [feature] msg:refuse_when_unavailable.is_not_available_in_the_current
            self.report(
                {"ERROR"},
                iface_("{name} is not available in the current state").format(
                    name=iface_(owner.bl_label)
                ),
            )
            return {"CANCELLED"}
        return inner(self, context)

    cls.execute = execute
    return cls


def not_taken_up(op):
    """Report that the add-on turned the operator's request down, and cancel.

    The poll passed on the state before the events still queued; a request
    processed after one of them (a lost server) can be refused all the same.
    The reason is what the panel's status line then says.
    """
    from .facade import communicator

    op.report({"ERROR"}, iface_(communicator.info.status.value))
    return {"CANCELLED"}
