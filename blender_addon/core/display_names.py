# File: display_names.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# What a name the user reads and picks by may hold. A group, collider, pin,
# vertex group, profile entry or object name is drawn in a one-line label,
# listed in dropdowns and quoted in messages, and most are looked up by the
# text the user sees. The panel's fields cannot type a line break or a tab,
# and a name holding one, a bidirectional control (which reverses how the
# rest of the line is drawn) or nothing but spaces cannot be told apart from
# another on screen. Every route that names something asks here, so the
# panel, the MCP tools and the Python API accept the same names.

import unicodedata
from ..i18n.text import iface_

# The bidirectional formatting characters (Unicode UAX #9): each changes the
# order in which the text after it is drawn, so a name holding one reads as
# a different name. Zero-width joiners are not among them: Persian and
# emoji sequences need those.
_BIDI_CONTROLS = frozenset(
    "؜‎‏‪‫‬‭‮⁦⁧⁨⁩"
)


def name_text_refusal(label: str, value: str, *, allow_empty: bool = False) -> str:
    """Why *value* cannot be the name *label* describes, or "" when it can.

    A name is refused when it is blank (empty, unless *allow_empty*, or only
    spaces), or holds a control character (a line break, a tab, NUL), a line
    or paragraph separator, or a bidirectional control.
    """
    if not isinstance(value, str):
        return iface_("{label} must be a string").format(label=label)
    if value == "" and allow_empty:
        return ""
    if not value.strip():
        return iface_("{label} is blank: a name has to show something to pick it by").format(
            label=label)
    return unshowable_character_refusal(label, value)


def unshowable_character_refusal(label: str, value: str) -> str:
    """Why *value* holds a character no one-line field can show, or "".

    The character rule of ``name_text_refusal`` alone, for a text field that
    may be blank (a project name, emptied in the panel, is refused when it
    is used).
    """
    for ch in value:
        if ch in _BIDI_CONTROLS or unicodedata.category(ch) in ("Cc", "Zl", "Zp"):
            return iface_(
                "{label} holds U+{code} ({character}), which a one-line name cannot "
                "show: it breaks the line or reorders the text drawn after it"
            ).format(label=label, code="%04X" % ord(ch),
                     character=unicodedata.name(ch, iface_("a control character")))
    return ""
