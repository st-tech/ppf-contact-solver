# File: _session_values_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# The session values no run can start with, or that mean nothing, refused when
# the session is built.

import math

from ._compat_ import kept_as_it_ran

# Session numbers that switch something off at 0 and mean nothing below it.
NOT_NEGATIVE = (
    "air-density",
    "air-friction",
    "isotropic-air-friction",
    "air-drag-coefficient",
    "air-drag-low-speed",
)

# Session numbers that mean nothing at 0 either: a barrier or tolerance of no
# width, a search direction of no length, a divisor of zero.
POSITIVE = (
    "constraint-ghat",
    "constraint-tol",
    "ccd-eps",
    "max-dx",
    "friction-eps",
    "eiganalysis-eps",
    "target-toi",
)


def refuse_bad_session_values(param) -> None:
    """Refuse a session value no run can start with, naming it.

    Each of these otherwise stops later with an error that does not say which
    value did it (a division by zero, a parser dump, a failed linear solve).

    Args:
        param: The session's ``ParamManager``.

    Raises:
        ValueError: ``fps`` is not positive and finite, ``frames``, a step
            count or ``cg-max-iter`` is negative, the starting ``gravity``
            holds a NaN, a value of ``NOT_NEGATIVE`` is below 0, or one of
            ``POSITIVE`` is 0 or below.
    """

    def refuse(key, value, rule):
        raise ValueError(f"'{key}' is {value}: {rule}")

    for value in param.values("fps"):
        if not 0.0 < float(value) < math.inf:
            refuse("fps", value, "the frame rate must be a positive number")
    for key in ("frames", "min-newton-steps", "max-newton-steps", "cg-max-iter"):
        value = param.get(key)
        if value < 0:
            refuse(key, value, "it must be 0 or more")

    def components(value):
        return value if isinstance(value, (list, tuple)) else [value]

    value = param.get("gravity")
    if any(math.isnan(float(v)) for v in components(value)):
        refuse("gravity", value, "every component must be a finite number")
    # These ran, and still do, on a scene that never needed them: one with
    # nothing to solve for, such as static or wholly pinned geometry.
    ran = "a run that has anything to solve for stops on it"
    if param.get("cg-max-iter") == 0:
        kept_as_it_ran(f"'cg-max-iter' is 0: it must be 1 or more, and {ran}")
    value = param.get("cg-tol")
    if not value > 0.0:
        kept_as_it_ran(f"'cg-tol' is {value}: it must be positive, and {ran}")
    for value in param.values("gravity"):
        if not all(math.isfinite(float(v)) for v in components(value)):
            kept_as_it_ran(
                f"'gravity' is {value}: every component must be a finite number, "
                f"and {ran}"
            )
    for key in NOT_NEGATIVE:
        for value in param.values(key):
            if not 0.0 <= float(value) < math.inf:
                refuse(key, value, "it must be 0 or more")
    for key in POSITIVE:
        for value in param.values(key):
            if not 0.0 < float(value) < math.inf:
                refuse(key, value, "it must be more than 0")
