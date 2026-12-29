# File: nodes/review.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a confirmation of Run Actions or Apply lists, cut to fit the dialog.
# Blender drops the middle of a label too wide for it, so each line is measured
# in the interface font and wrapped. What the dialog has no room for is counted,
# and all of it is put in a text of the file.

from __future__ import annotations

import json

import blf  # pyright: ignore
import bpy  # pyright: ignore

from . import guard

# Marks the text this module writes, so a text of the same name is left alone.
_MARK = "ppf_review"
_TEXT_NAME = "Run Actions Review"
# What of a dialog's width the frame, the box and the margins take.
_MARGIN = 64


def fitting(context, width: int):
    """Whether a line fits a label of a dialog *width* wide."""
    scale = context.preferences.system.ui_scale
    size = context.preferences.ui_styles[0].widget.points * scale
    room = (width - _MARGIN) * scale

    def fits(line: str) -> bool:
        blf.size(0, size)
        return blf.dimensions(0, line)[0] <= room
    return fits


def rows(context, asks: list, width: int = 560) -> str:
    """*asks*, each ``(title, reason, lines)``, as JSON for the dialog to draw."""
    blocks, lines, steps = guard.layout(asks, fitting(context, width))
    shown = {"blocks": blocks, "steps": steps}
    if lines or steps:
        shown["text"] = _write(asks)
    return json.dumps(shown)


def _write(asks: list) -> str:
    """Put all of *asks* in a text of the file, and give its name."""
    text = next((t for t in bpy.data.texts if t.get(_MARK)), None)
    if text is None:
        text = bpy.data.texts.new(_TEXT_NAME)
        text[_MARK] = True
    text.from_string("".join(f"# {name}: {reason}\n" + "".join(f"{line}\n" for line in lines) + "\n"
                             for name, reason, lines in asks))
    return text.name
