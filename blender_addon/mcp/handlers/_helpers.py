# License: GPL-3.0-or-later
"""Internal helpers shared across handler modules.

Kept out of the ``from .<module> import *`` re-exports in __init__.py so
nothing here leaks into the public handler namespace.
"""


def check_vec3_validation(name: str, v):
    """Coerce ``v`` to a length-3 float tuple, raising ValidationError."""
    from ..decorators import ValidationError
    from ...core.utils import check_vec3
    return check_vec3(name, v, ValidationError)


def refuse_cancelled(result, refused: str) -> None:
    """Raise when an operator a handler ran answered CANCELLED.

    ``bpy.ops`` raises on an operator's ERROR report, but an operator that
    refuses with a WARNING returns CANCELLED in silence, so a handler that
    ignores the result reports a change the operator never made. *refused*
    says what was refused and why.
    """
    from ..decorators import MCPError
    if "CANCELLED" in result:
        raise MCPError(refused)


def output_path(filepath: str) -> str:
    """The absolute path a tool writes *filepath* to.

    A leading "//" is relative to the .blend, so a file never saved has nothing
    to resolve it against: ``bpy.path.abspath`` would hand it to Blender's
    working directory, which the caller cannot see, so it is refused.
    """
    import os

    import bpy  # pyright: ignore

    from ..decorators import MCPError
    if filepath.startswith("//") and not bpy.data.filepath:
        raise MCPError(
            f"{filepath!r} is relative to the .blend, which has not been saved; "
            "save it first, or pass an absolute path"
        )
    return os.path.abspath(bpy.path.abspath(filepath))


def refuse_unshown(written, shown: str, remedy: str) -> None:
    """Refuse values for fields the panel does not offer as things stand.

    *written* names the fields the call gave, *shown* says when the panel
    draws them and *remedy* what brings them up. A value stored behind a
    switch that is off is read by nothing, so the call would report a change
    that changes nothing.
    """
    from ..decorators import ValidationError

    if not written:
        return
    raise ValidationError(
        f"{', '.join(written)}: the panel offers this only {shown}; {remedy}. "
        "Nothing was written."
    )


def holds(owner, name: str, value) -> bool:
    """Whether *owner* already holds *value* in its property *name*.

    A tool that reports a field the panel hides, beside the ones it shows,
    is handed the whole report back by a client that writes it. Writing a
    value the field holds already is not a change to it, so a refusal that
    exists for a hidden or greyed field leaves it out: the field stays as it
    is and the call asks for nothing the panel withholds.
    """
    held = getattr(owner, name)
    if isinstance(value, list | tuple):
        return tuple(held) == tuple(value)
    return held == value
