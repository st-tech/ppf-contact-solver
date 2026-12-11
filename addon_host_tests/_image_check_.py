# File: addon_host_tests/_image_check_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core.image_check.incomplete_image, which capture_viewport_image and Debug
# Render ask before a staged image replaces the user's file: Blender answers
# FINISHED for an image it could not write to the end. A whole PNG, JPEG,
# BMP and WebP pass; each cut short by one byte or more is refused, as is
# an empty file.
#
#   python -m pytest addon_host_tests/_image_check_.py

from __future__ import annotations

import struct
import zlib

import pytest

from conftest import load_addon_module


@pytest.fixture
def ic():
    return load_addon_module("core.image_check")


def _png() -> bytes:
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(
            ">I", zlib.crc32(kind + body))
    header = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    pixels = zlib.compress(b"\x00" + b"\xff\x00\x00" * 2 + b"\x00" + b"\x00\xff\x00" * 2)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", pixels) + chunk(b"IEND", b""))


def _bmp() -> bytes:
    body = b"\x00" * 40 + b"\x00" * 16
    return b"BM" + struct.pack("<I", 14 + len(body)) + b"\x00" * 8 + body


def _webp() -> bytes:
    body = b"WEBPVP8L" + b"\x00" * 12
    return b"RIFF" + struct.pack("<I", len(body)) + body


_WHOLE = {
    "png": _png(),
    "jpeg": b"\xff\xd8\xff\xe0" + b"\x00" * 20 + b"\xff\xd9",
    "bmp": _bmp(),
    "webp": _webp(),
}


@pytest.mark.parametrize("kind", sorted(_WHOLE))
def test_whole_passes_and_cut_short_is_refused(ic, tmp_path, kind):
    data = _WHOLE[kind]
    path = tmp_path / f"image.{kind}"
    path.write_bytes(data)
    assert ic.incomplete_image(str(path)) is None
    for keep in (len(data) - 1, len(data) // 2, 12):
        path.write_bytes(data[:keep])
        refusal = ic.incomplete_image(str(path))
        assert refusal is not None and str(keep) in refusal, (kind, keep, refusal)


def test_png_with_bytes_after_its_end_is_refused(ic, tmp_path):
    path = tmp_path / "image.png"
    path.write_bytes(_png() + b"junk")
    assert ic.incomplete_image(str(path)) is not None


def test_missing_file_is_refused(ic, tmp_path):
    assert "cannot be read back" in ic.incomplete_image(str(tmp_path / "none.png"))
