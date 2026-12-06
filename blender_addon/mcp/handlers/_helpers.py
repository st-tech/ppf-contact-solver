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
