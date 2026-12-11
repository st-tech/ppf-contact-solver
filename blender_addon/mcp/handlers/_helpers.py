# License: GPL-3.0-or-later
"""Internal helpers shared across handler modules.

Kept out of the ``from .<module> import *`` re-exports in __init__.py so
nothing here leaks into the public handler namespace.
"""


def same_path(a: str, b: str, path_module=None) -> bool:
    """Whether *a* and *b* name the same file on this system.

    A file that exists is asked of the file system, which sees a volume that
    ignores case (macOS's as well as Windows'; ``normcase`` folds case on
    Windows only) and both slashes on Windows. A file that is not there
    compares by its spelling, normalized as this system would. *path_module*
    is ``os.path`` unless a test stands another system's in.
    """
    from ...core.file_identity import same_file

    return same_file(a, b, path_module)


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
    working directory, which the caller cannot see, so it is refused. A
    leading "~" is the user's home, as the profile tools read it. Any other
    path that is not absolute would land in that same working directory (a
    "~" never expanded became a folder named "~" there), so it is refused
    too, as the profile tools refuse it.
    """
    import os

    import bpy  # pyright: ignore

    from ..decorators import MCPError
    if filepath.startswith("//") and not bpy.data.filepath:
        raise MCPError(
            f"{filepath!r} is relative to the .blend, which has not been saved; "
            "save it first, or pass an absolute path"
        )
    resolved = os.path.expanduser(bpy.path.abspath(filepath))
    if not os.path.isabs(resolved):
        raise MCPError(
            f"{filepath!r} is not an absolute path, so it would be written "
            "relative to the folder Blender was started in; pass an absolute "
            "path, or a '//' path relative to the saved .blend"
        )
    return os.path.abspath(resolved)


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


def refuse_zero_directions(refusals) -> None:
    """Refuse a call that would leave a zero-length direction or axis carrying
    a nonzero magnitude (``core.direction_pairs``).

    Transfer refuses that shape when it encodes the scene, long after the call
    that stored it; the panel stores it as the in-between state of typing one
    field after the other, but an MCP call sets a whole state at once. The
    caller passes the refusals of the state the call results in, before
    anything is written.
    """
    from ..decorators import ValidationError

    refusals = [r for r in refusals if r]
    if refusals:
        raise ValidationError(" ".join(refusals) + " Nothing was written.")
