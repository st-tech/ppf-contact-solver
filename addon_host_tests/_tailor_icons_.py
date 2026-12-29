# File: _tailor_icons_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Tailor icon set: every name has its 64 px and 32 px PNG, with alpha, not
# empty, and the committed PNGs are what make_icons.py draws. No Blender needed.

import importlib.util
import os
import struct
import tempfile
import zlib

import pytest

ICONS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "blender_addon", "ui", "icons")

REQUIRED = (
    "tailor_mode sew seam run_a run_b reverse swap notch notch_auto ease_uniform "
    "ease_middle ease_start ease_end stride find_seams bring_together undo clear "
    "leave tie gap_close gap_far warn ok eye_on eye_off trash select rename rebuild firm_edge fasten fasten_bend topstitch bar_tack buttonhole turned_edge allowance tack "
    "piece pair ease_matched ease_ok ease_heavy ease_mismatch group_add help finished "
    "fold fold_flip fold_pose pleat make_cloth make_body fabric check weld weld_closed bend_one arrange hold slides start_here first_start sew_first").split()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _names():
    with open(os.path.join(ICONS, "__init__.py"), encoding="utf-8") as f:
        source = f.read()
    import ast
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "ICON_NAMES":
            return list(ast.literal_eval(node.value))
    raise AssertionError("ICON_NAMES missing")


def _rgba(path):
    """(width, height, rows of RGBA bytes) of an 8-bit RGBA PNG, no Pillow."""
    with open(path, "rb") as f:
        data = f.read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", path
    pos, idat, header = 8, b"", None
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    w, h, depth, ctype = header[:4]
    assert (depth, ctype) == (8, 6), "%s is not 8-bit RGBA" % path
    raw = zlib.decompress(idat)
    stride = w * 4
    rows, prev = [], bytearray(stride)
    for y in range(h):
        base = y * (stride + 1)
        ft, line = raw[base], bytearray(raw[base + 1:base + 1 + stride])
        for i in range(stride):
            a = line[i - 4] if i >= 4 else 0
            b = prev[i]
            c = prev[i - 4] if i >= 4 else 0
            if ft == 1:
                line[i] = (line[i] + a) & 255
            elif ft == 2:
                line[i] = (line[i] + b) & 255
            elif ft == 3:
                line[i] = (line[i] + (a + b) // 2) & 255
            elif ft == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                line[i] = (line[i] + pred) & 255
        rows.append(line)
        prev = line
    return w, h, rows


def test_names_are_unique_and_complete():
    names = _names()
    assert len(set(names)) == len(names)
    assert sorted(names) == sorted(REQUIRED)


@pytest.mark.parametrize("name", REQUIRED)
def test_png_sizes_alpha_and_content(name):
    for suffix, size in ((".png", 64), ("@32.png", 32)):
        path = os.path.join(ICONS, "png", name + suffix)
        assert os.path.isfile(path), path
        w, h, rows = _rgba(path)
        assert (w, h) == (size, size), path
        alpha = [row[i] for row in rows for i in range(3, len(row), 4)]
        assert max(alpha) == 255, "%s is fully transparent" % path
        assert min(alpha) == 0, "%s has no transparent margin" % path
        assert sum(1 for a in alpha if a) > size * size // 25, "%s is nearly empty" % path


def test_png_directory_has_no_strays():
    want = {n + s for n in REQUIRED for s in (".png", "@32.png")}
    assert set(os.listdir(os.path.join(ICONS, "png"))) == want


def test_committed_pngs_are_the_generators_output():
    pytest.importorskip("PIL")
    gen = _load("make_icons", os.path.join(ICONS, "make_icons.py"))
    assert sorted(gen.NAMES) == sorted(REQUIRED)
    with tempfile.TemporaryDirectory() as out:
        gen.render_all(out)
        for name in REQUIRED:
            for suffix in (".png", "@32.png"):
                a = _rgba(os.path.join(out, name + suffix))
                b = _rgba(os.path.join(ICONS, "png", name + suffix))
                assert a[:2] == b[:2] and a[2] == b[2], name + suffix + " differs from make_icons.py"
