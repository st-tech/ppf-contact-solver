# File: float_text.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The decimal a C float was written with.
#
# The add-on's numbers live in float properties and in the solver's single
# precision frames, so a number read from them is the double a float widens
# to: a 0.3 reads back as 0.30000001192092896. A reply, a profile file or a
# message shows the shortest decimal that is the same float instead, which is
# what a user wrote and what writing it back stores.

from __future__ import annotations

import math
import struct


# The smallest magnitude that rounds past the largest float: struct cannot
# pack it. (2**128 - 2**103, the halfway point, which rounds to even.)
_PAST_FLOAT = 3.4028235677973366e+38


def _packed(value: float) -> bytes | None:
    """The single-precision bytes of *value*, or None for a magnitude no
    float holds (infinity and NaN are packed as they are)."""
    if math.isfinite(value) and abs(value) >= _PAST_FLOAT:
        return None
    return struct.pack("f", value)


def float32_decimal(value: float) -> float:
    """The shortest decimal whose single-precision image is *value*'s.

    A float property is a C float, and so are the limits it reports, so a
    minimum registered as 0.001 reads back as 0.0010000000474974513. A schema
    stating that double would refuse the 0.001 a client means, which the
    property itself stores at exactly its limit, so the schema states the
    decimal the registration was written with instead.
    """
    packed = _packed(value)
    if packed is None:
        return float(value)
    for digits in range(1, 18):
        text = "%.*g" % (digits, value)
        # A short decimal just past the largest float has no image.
        if _packed(float(text)) == packed:
            return float(text)
    return float(value)


def decimal_floats(value):
    """*value* with every float a C float widened to a double given as the
    decimal it was written with (0.3, not 0.30000001192092896).

    The add-on's numbers live in float properties and in the solver's single
    precision frames, so a reply read from them carries the double of a
    float. The shortest decimal that is the same float is what a user wrote,
    and a client writing it back stores the same value. A double that is not
    exactly a float, or that is short already, is left as it is.
    """
    if isinstance(value, float):
        if len(repr(value)) <= 12 or not math.isfinite(value):
            return value
        packed = _packed(value)
        if packed is None or struct.unpack("f", packed)[0] != value:
            return value
        return float32_decimal(value)
    if isinstance(value, dict):
        return {key: decimal_floats(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [decimal_floats(item) for item in value]
    return value
