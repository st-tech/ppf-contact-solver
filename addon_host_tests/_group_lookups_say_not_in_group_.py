# File: _group_lookups_say_not_in_group_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An object no group ever held has no identifier, and a handler that looks an
# object up in a group answered only "Object 'X' has no UUID": a client could
# not tell that the object was simply never added. Every such refusal is worded
# by one helper, which says the object is not in the group and why.

import os
import re

HANDLERS = os.path.join(
    os.path.dirname(__file__), "..", "blender_addon", "mcp", "handlers")


def _sources():
    for name in sorted(os.listdir(HANDLERS)):
        if name.endswith(".py"):
            with open(os.path.join(HANDLERS, name), encoding="utf-8") as f:
                yield name, f.read()


def test_no_handler_raises_a_bare_has_no_uuid():
    # The one allowed spelling is the helper's own text, which carries the
    # group and the reason after it.
    bare = []
    for name, text in _sources():
        for m in re.finditer(r"has no UUID", text):
            tail = text[m.end():m.end() + 40]
            if not tail.startswith(", so it is not in group") and \
                    not tail.startswith(", so it was not part of a solve"):
                bare.append((name, text.count("\n", 0, m.start()) + 1))
    assert bare == [], bare


def test_the_helper_names_the_group_and_the_cause():
    with open(os.path.join(HANDLERS, "group.py"), encoding="utf-8") as f:
        text = f.read()
    body = text[text.index("def _unidentified_reason"):]
    body = body[:body.index("\n\n\n")]
    assert "is not in group" in body
    assert "never added to a group" in body
