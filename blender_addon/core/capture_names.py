# File: capture_names.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Which vertex-group names a pin's capture file can be named after. No imports,
# so a host test can run the rule for a platform other than the one it runs on.

from __future__ import annotations

from ..i18n.text import iface_

# What a Windows file name cannot hold: the reserved characters (':' also opens
# an NTFS data stream, so a name with one is written as a hidden stream of
# another file), a backslash (a folder) and the control characters. A pin's
# capture file is named after its vertex group, so the group's name has to
# be one Windows accepts. The Linux and macOS mapping is unchanged.
_WIN_RESERVED_NAME_CHARS = frozenset('<>:"\\|?*')


def pin_anim_name_refusal(vg_name: str, platform: "str | None" = None) -> str:
    """Why a pin on vertex group *vg_name* cannot keep a capture file on
    *platform* (default: this one), or "" when it can."""
    import sys
    if (platform if platform is not None else sys.platform) != "win32":
        return ""
    bad = sorted({c for c in vg_name
                  if c in _WIN_RESERVED_NAME_CHARS or ord(c) < 32})
    if not bad:
        return ""
    shown = " ".join(repr(c)[1:-1] for c in bad)
    return iface_(
        "the vertex group '{vg_name}' holds {chars}, which a Windows file name "
        "cannot, and the pin's captured deformation is a file named after it; "
        "rename the group without < > : \" | ? * and backslash"
    ).format(vg_name=vg_name, chars=shown)


def rename_name_refusal(new_name: str, has_capture: bool,
                        platform: "str | None" = None) -> str:
    """Why a pin that is renamed to *new_name* cannot take its capture along,
    or "". A pin with no capture has no file to name, so any name a vertex
    group may carry (``::`` included) is accepted; the capture entry asks the
    rule again when a capture is made."""
    if not has_capture:
        return ""
    return pin_anim_name_refusal(new_name, platform)


def same_capture_file(name_a: str, name_b: str,
                      platform: "str | None" = None) -> bool:
    """Whether pins on vertex groups *name_a* and *name_b* of one object would
    write their captures to one file.

    The file is named after the group with spaces and slashes made
    underscores, and Windows and macOS file systems hold one file under names
    that differ only in letter case ("Edge" and "edge"), so there the case is
    ignored too, as that file system ignores it: two pins that read as two
    groups would overwrite each other's capture. On Linux the case tells
    names apart.
    """
    import sys
    import unicodedata
    system = platform if platform is not None else sys.platform

    def stem(name: str) -> str:
        text = name.replace(" ", "_").replace("/", "_")
        if system == "win32":
            # NTFS compares through a table that maps each UTF-16 unit to one
            # upper-case unit: "a" is "A", but "ß" is not "ss" (a full case
            # fold would call two files that are two the same file). The table
            # holds the 65536 units of the basic plane only: a letter beyond
            # it (Deseret "\U00010428" and "\U00010400") has no upper case
            # there, so those are two files.
            return "".join(
                c.upper() if ord(c) <= 0xFFFF and len(c.upper()) == 1 else c
                for c in text)
        if system == "darwin":
            # APFS and HFS+ fold case in full and ignore the normal form of
            # the name ("é" typed as one character or as e + accent).
            return unicodedata.normalize("NFD", text).casefold()
        return text

    return stem(name_a) == stem(name_b)
