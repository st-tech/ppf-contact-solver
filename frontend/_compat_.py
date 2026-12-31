# File: _compat_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
"""Script forms an earlier release accepted, carried forward.

The frontend's one place for backward compatibility. A script that ran keeps
running: what it wrote is read as it was then, and it is told.
"""

import warnings
from typing import Any

import numpy as np

from ._param_ import ParamHolder


# Values earlier releases took that are now refused, by the owner's decision of
# 2026-12-30: they have no meaning, so nothing is carried forward and a script
# or saved session holding one stops at build with a message naming it. The
# rules live in `_session_values_` and `Scene._check_material_meaning`; this is
# the record, per value: what is no longer accepted.
NOW_REFUSED = {
    "air-density": "below 0",
    "air-friction": "below 0",
    "isotropic-air-friction": "below 0",
    "air-drag-coefficient": "below 0",
    "air-drag-low-speed": "below 0",
    "constraint-ghat": "0 or below",
    "constraint-tol": "0 or below",
    "ccd-eps": "0 or below",
    "max-dx": "0 or below",
    "friction-eps": "0 or below",
    "eiganalysis-eps": "0 or below",
    "target-toi": "0 or below",
    "contact-offset": "below 0",
    "stitch-stiffness": "below 0",
    "sand-friction": "below 0",
    "sand-particle-mass": "0 or below",
    "shrink": "other than 1 on a shell or static surface",
}


def carried_number(key: str, value: Any, default: Any) -> Any:
    """*value* for a number-valued material parameter, as earlier releases read it.

    A material value was converted by ``float`` when the scene was built, so
    True and False stood for 1 and 0, and text spelling a number for that
    number. Any other value is returned as given.
    """
    if type(default) is not float or not isinstance(value, (bool, np.bool_, str)):
        return value
    try:
        number = float(value)
    except ValueError:
        return value  # no release read it; the parameter refuses it
    warnings.warn(
        f"'{key}' was given {value!r} and takes a number: read as {number}",
        FutureWarning,
        stacklevel=3,
    )
    return number


def kept_as_it_ran(message: str) -> None:
    """Say that a form earlier releases ran with a usable result is let through.

    Args:
        message (str): What the script holds and why it means nothing.
    """
    warnings.warn(message, FutureWarning, stacklevel=3)


def checkable_indices(E: np.ndarray) -> np.ndarray:
    """*E* as the asset bounds check reads it, warning of a negative index.

    A release accepted an asset holding one: an asset no scene used, or the
    tetrahedra of a static object, built and ran. `Scene.build` refuses one
    that is simulated or collided with, which never ran.
    """
    E = np.asarray(E)
    if E.size and np.issubdtype(E.dtype, np.signedinteger) and int(E.min()) < 0:
        kept_as_it_ran(
            f"an element array contains index {int(E.min())}: an index cannot be "
            "negative, and a scene that uses it is refused when it is built"
        )
        return np.maximum(E, 0).astype(E.dtype)
    return E


class ObjectParamHolder(ParamHolder):
    """An object's material parameters, taking the forms scripts have used."""

    def set(self, key: str, value: Any) -> "ParamHolder":
        if key in self.key_list():
            value = carried_number(key, value, self._default_param[key][0])
        return super().set(key, value)
