# File: image_check.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Whether an image file Blender just wrote is whole.

Blender's image writers do not report a write that fails part way: a full
disk or a file size limit leaves the first bytes of the image on disk, and
the render operator still answers FINISHED. A writer that renders into a
staged path (``core.replace_file.replacing``) asks here before that path
replaces the destination, so a cut-short image never takes the place of the
one that was there.

PNG, JPEG, BMP and WebP are read for their own structure, which says where
the file ends. Any other format is read back through Blender, whose readers
refuse a file that ends early.
"""

from __future__ import annotations

import os
import struct

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_whole(data: bytes) -> bool:
    """The chunks run to an IEND chunk that ends the file exactly."""
    at = len(_PNG_SIGNATURE)
    while at + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[at:at + 8])
        at += 8 + length + 4
        if kind == b"IEND":
            return at == len(data)
    return False


def _jpeg_whole(data: bytes) -> bool:
    return data.endswith(b"\xff\xd9")


def _bmp_whole(data: bytes) -> bool:
    return len(data) >= 6 and struct.unpack("<I", data[2:6])[0] == len(data)


def _webp_whole(data: bytes) -> bool:
    return len(data) >= 12 and struct.unpack("<I", data[4:8])[0] + 8 == len(data)


def _blender_refusal(path: str, size: int) -> str | None:
    """Why Blender cannot read the image back whole, or None when it can."""
    import bpy  # pyright: ignore

    try:
        image = bpy.data.images.load(path, check_existing=False)
    except RuntimeError as e:
        return f"Blender cannot read back the {size} bytes it wrote ({e})"
    try:
        width, height = image.size
        if width > 0 and height > 0 and len(image.pixels) == width * height * image.channels:
            return None
        return _cut_short(size)
    finally:
        bpy.data.images.remove(image)


def _cut_short(size: int) -> str:
    return (
        f"Blender wrote only {size} bytes of the image, which ends early: "
        "the disk is full or a file size limit was reached"
    )


def incomplete_image(path: str) -> str | None:
    """Why the image file at *path* is not whole, or None when it is."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        return f"the image cannot be read back ({e})"
    if data.startswith(_PNG_SIGNATURE):
        whole = _png_whole(data)
    elif data.startswith(b"\xff\xd8"):
        whole = _jpeg_whole(data)
    elif data.startswith(b"BM"):
        whole = _bmp_whole(data)
    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        whole = _webp_whole(data)
    else:
        return _blender_refusal(path, size)
    return None if whole else _cut_short(size)
